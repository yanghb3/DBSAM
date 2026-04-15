import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, JumpingKnowledge, global_add_pool
from torch_geometric.utils import to_dense_batch


def global_sort_pool_indices(x, batch, k):
    """Return top-k node indices per graph sorted by the last feature channel."""

    dense_x, mask = to_dense_batch(x, batch)
    dense_scores = dense_x[:, :, -1].masked_fill(~mask, float("-inf"))

    max_nodes = dense_x.size(1)
    local_indices = torch.arange(max_nodes, device=x.device).unsqueeze(0).expand_as(dense_scores)
    local_indices = local_indices.masked_fill(~mask, -1)

    sorted_positions = torch.argsort(dense_scores, dim=-1, descending=True)
    topk = min(k, max_nodes)
    topk_positions = sorted_positions[:, :topk]
    topk_indices = local_indices.gather(1, topk_positions)

    if topk < k:
        pad = torch.full(
            (topk_indices.size(0), k - topk),
            fill_value=-1,
            dtype=topk_indices.dtype,
            device=topk_indices.device,
        )
        topk_indices = torch.cat([topk_indices, pad], dim=1)

    return topk_indices


class ReviewMolecularProfileGNN(nn.Module):
    """
    Adaptation of the spatially-aware GIN model from
    Cassie07/Review_Molecular_profile_prediction_GNN.
    """

    def __init__(self, input_dim=2048, hidden_dim=256, num_classes=2, topk=20, dropout=0.5):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.topk = topk
        self.dropout = dropout

        nn1 = nn.Sequential(nn.Linear(input_dim, hidden_dim))
        self.conv1 = GINConv(nn1)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        nn2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim))
        self.conv2 = GINConv(nn2)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        nn3 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim))
        self.conv3 = GINConv(nn3)

        self.jump = JumpingKnowledge("max")

        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, hidden_dim // 4)
        self.fc3 = nn.Linear(hidden_dim // 4, num_classes)

    def forward(self, data, return_features=False):
        x = torch.nan_to_num(data.x.float(), nan=0.0, posinf=1e6, neginf=-1e6)
        edge_index = data.edge_index
        batch = data.batch

        h = []

        x = F.relu(self.conv1(x, edge_index))
        x = self.bn1(x)
        h.append(x)

        x = F.relu(self.conv2(x, edge_index))
        x = self.bn2(x)
        h.append(x)

        x = F.relu(self.conv3(x, edge_index))
        h.append(x)

        x = self.jump(h)
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        select_index = global_sort_pool_indices(x, batch, self.topk)
        pooled = global_add_pool(x, batch)
        pooled = torch.nan_to_num(pooled, nan=0.0, posinf=1e6, neginf=-1e6)

        hidden = self.fc1(pooled)
        hidden = F.relu(F.dropout(hidden, p=self.dropout, training=self.training))
        features = F.relu(self.fc2(hidden))
        logits = self.fc3(features)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6)
        y_prob = F.softmax(logits, dim=1)
        y_hat = torch.topk(logits, 1, dim=1)[1]

        results_dict = {"select_index": select_index}
        if return_features:
            results_dict["features"] = features

        return logits, y_prob, y_hat, results_dict
