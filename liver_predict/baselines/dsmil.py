import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FCLayer(nn.Module):
    """Official DSMIL instance classifier used for pre-computed patch features."""

    def __init__(self, in_size, out_size=1):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_size, out_size))

    def forward(self, feats):
        logits = self.fc(feats)
        return feats, logits


class IClassifier(nn.Module):
    """Official DSMIL image encoder + instance classifier wrapper."""

    def __init__(self, feature_extractor, feature_size, output_class):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.fc = nn.Linear(feature_size, output_class)

    def forward(self, x):
        feats = self.feature_extractor(x)
        feats = feats.view(feats.shape[0], -1)
        logits = self.fc(feats)
        return feats, logits


class BClassifier(nn.Module):
    """Official DSMIL bag classifier."""

    def __init__(self, input_size, output_class, dropout_v=0.0, nonlinear=True, passing_v=False):
        super().__init__()
        if nonlinear:
            self.q = nn.Sequential(
                nn.Linear(input_size, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.Tanh(),
            )
        else:
            self.q = nn.Linear(input_size, 128)

        if passing_v:
            self.v = nn.Sequential(
                nn.Dropout(dropout_v),
                nn.Linear(input_size, input_size),
                nn.ReLU(),
            )
        else:
            self.v = nn.Identity()

        self.fcc = nn.Conv1d(output_class, output_class, kernel_size=input_size)

    def forward(self, feats, classes):
        device = feats.device
        values = self.v(feats)
        queries = self.q(feats).view(feats.shape[0], -1)

        _, sorted_indices = torch.sort(classes, dim=0, descending=True)
        critical_feats = torch.index_select(feats, dim=0, index=sorted_indices[0, :])
        critical_queries = self.q(critical_feats)

        scale = torch.sqrt(torch.tensor(queries.shape[1], dtype=torch.float32, device=device))
        attention = torch.mm(queries, critical_queries.transpose(0, 1))
        attention = F.softmax(attention / scale, dim=0)

        bag_features = torch.mm(attention.transpose(0, 1), values)
        bag_features = bag_features.view(1, bag_features.shape[0], bag_features.shape[1])
        bag_logits = self.fcc(bag_features).view(1, -1)
        return bag_logits, attention, bag_features


class MILNet(nn.Module):
    """Official DSMIL network wrapper."""

    def __init__(self, i_classifier, b_classifier):
        super().__init__()
        self.i_classifier = i_classifier
        self.b_classifier = b_classifier

    def forward(self, x):
        feats, classes = self.i_classifier(x)
        prediction_bag, attention, bag_features = self.b_classifier(feats, classes)
        return classes, prediction_bag, attention, bag_features


class DualMagnificationDSMIL(nn.Module):
    """
    DSMIL with tree-style multi-scale fusion adapted to the local paired-data pipeline.

    This keeps the official DSMIL `FCLayer/BClassifier/MILNet` implementation and
    applies the repository's `tree_fusion` idea at runtime using `mag1` + `mag6`
    bags from `load_paired_data(...)`.
    """

    def __init__(
        self,
        input_dim=2048,
        n_classes=2,
        tree_fusion="cat",
        dropout_v=0.0,
        nonlinear=True,
        passing_v=False,
        fusion_alpha=0.25,
        primary_mag="mag6",
        average_scores=False,
    ):
        super().__init__()
        if tree_fusion not in {"cat", "fusion"}:
            raise ValueError("tree_fusion must be 'cat' or 'fusion'.")
        if primary_mag not in {"mag1", "mag6"}:
            raise ValueError("primary_mag must be 'mag1' or 'mag6'.")

        fused_input_dim = input_dim * 2 if tree_fusion == "cat" else input_dim
        i_classifier = FCLayer(in_size=fused_input_dim, out_size=n_classes)
        b_classifier = BClassifier(
            input_size=fused_input_dim,
            output_class=n_classes,
            dropout_v=dropout_v,
            nonlinear=nonlinear,
            passing_v=passing_v,
        )

        self.milnet = MILNet(i_classifier, b_classifier)
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.tree_fusion = tree_fusion
        self.fusion_alpha = fusion_alpha
        self.primary_mag = primary_mag
        self.average_scores = average_scores
        self.fused_input_dim = fused_input_dim

    @staticmethod
    def _is_valid_data(data):
        return (
            data is not None
            and hasattr(data, "x")
            and data.x is not None
            and data.x.numel() > 0
            and not torch.all(data.x == 0)
        )

    @staticmethod
    def _get_coords(data):
        coords = getattr(data, "raw_pos", None)
        if coords is None:
            coords = getattr(data, "pos", None)
        if coords is None:
            raise ValueError("DSMIL dual-magnification fusion requires `raw_pos` or `pos` coordinates.")
        return coords.float()

    def _align_context_feats(self, primary_data, context_data):
        primary_x = primary_data.x.float()
        if not self._is_valid_data(context_data):
            return torch.zeros(primary_x.shape[0], self.input_dim, device=primary_x.device, dtype=primary_x.dtype)

        context_x = context_data.x.float()
        primary_coords = self._get_coords(primary_data)
        context_coords = self._get_coords(context_data)

        if context_x.shape[0] == 0:
            return torch.zeros(primary_x.shape[0], self.input_dim, device=primary_x.device, dtype=primary_x.dtype)

        matched_indices = torch.full(
            (primary_coords.shape[0],),
            fill_value=-1,
            dtype=torch.long,
            device=primary_coords.device,
        )

        context_lookup = {}
        for idx, coord in enumerate(context_coords.detach().cpu().tolist()):
            key = tuple(coord)
            if key not in context_lookup:
                context_lookup[key] = idx

        missing = []
        for idx, coord in enumerate(primary_coords.detach().cpu().tolist()):
            matched = context_lookup.get(tuple(coord))
            if matched is None:
                missing.append(idx)
            else:
                matched_indices[idx] = matched

        if missing:
            primary_missing = primary_coords[missing]
            distances = torch.cdist(primary_missing, context_coords)
            nearest = torch.argmin(distances, dim=1)
            matched_indices[missing] = nearest

        return torch.index_select(context_x, dim=0, index=matched_indices)

    def _fuse_tree_features(self, data_mag1, data_mag6):
        mag1_valid = self._is_valid_data(data_mag1)
        mag6_valid = self._is_valid_data(data_mag6)

        if self.primary_mag == "mag6" and mag6_valid:
            primary_data = data_mag6
            context_data = data_mag1 if mag1_valid else None
            primary_tag = "mag6"
        elif mag1_valid:
            primary_data = data_mag1
            context_data = data_mag6 if mag6_valid and self.primary_mag == "mag1" else None
            primary_tag = "mag1"
        elif mag6_valid:
            primary_data = data_mag6
            context_data = None
            primary_tag = "mag6"
        else:
            raise ValueError("At least one magnification bag must contain valid features.")

        primary_x = primary_data.x.float()
        context_x = self._align_context_feats(primary_data, context_data)

        if self.tree_fusion == "fusion":
            fused_feats = primary_x + self.fusion_alpha * context_x
        else:
            fused_feats = torch.cat([primary_x, context_x], dim=1)

        return fused_feats, primary_tag, primary_data

    def forward(self, data_mag1, data_mag6=None, return_features=False):
        fused_feats, primary_tag, primary_data = self._fuse_tree_features(data_mag1, data_mag6)
        instance_logits, bag_logits, attention, bag_features = self.milnet(fused_feats)

        max_prediction, _ = torch.max(instance_logits, dim=0, keepdim=True)
        score_logits = 0.5 * (bag_logits + max_prediction) if self.average_scores else bag_logits
        y_prob = torch.sigmoid(score_logits)

        if self.n_classes == 1:
            y_hat = (y_prob >= 0.5).long()
        else:
            y_hat = torch.topk(score_logits, 1, dim=1)[1]

        results_dict = {
            "attention": attention,
            "bag_features": bag_features,
            "fused_features": fused_feats,
            "primary_tag": primary_tag,
            "primary_coords": self._get_coords(primary_data),
            "max_prediction": max_prediction,
        }
        if return_features:
            results_dict["features"] = bag_features.reshape(bag_features.shape[0], -1)

        return instance_logits, bag_logits, y_prob, y_hat, results_dict
