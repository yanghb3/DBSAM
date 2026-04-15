import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.cuda.amp import autocast

from liver_predict.utils.run_utils import PROJECT_DIR

from liver_predict.config import Config
from liver_predict.data import load_paired_data
from liver_predict.baselines.dsmil import DualMagnificationDSMIL
from liver_predict.utils.visualization import (
    plot_calibration_curve,
    plot_dim_reduction,
    plot_pr_curve,
    plot_roc_curve,
    print_confusion_matrix,
)


def _resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _suffix_dir(path, suffix="_dsmil"):
    path = _resolve_path(path)
    base = os.path.basename(path)
    parent = os.path.dirname(path)
    if base.endswith(suffix):
        return path
    return os.path.join(parent, f"{base}{suffix}")


def _class_names(args):
    class_names = getattr(args, "CLASSNAME", getattr(args, "CLASS_NAMES", None))
    if class_names is None:
        return [str(i) for i in range(args.NUM_CLASSES)]
    if len(class_names) != args.NUM_CLASSES:
        raise ValueError(
            f"NUM_CLASSES={args.NUM_CLASSES} but len(CLASSNAME)={len(class_names)}. "
            "Please keep them consistent before evaluating DSMIL."
        )
    return list(class_names)


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _valid_mag6(data_mag6):
    return data_mag6 is not None and hasattr(data_mag6, "x") and data_mag6.x.numel() > 0 and not torch.all(data_mag6.x == 0)


def _check_label_range(labels, num_classes):
    label_min = int(labels.min().item())
    label_max = int(labels.max().item())
    if label_min < 0 or label_max >= num_classes:
        raise ValueError(
            f"Label out of range for DSMIL: min={label_min}, max={label_max}, num_classes={num_classes}"
        )


def _build_model(args, device):
    return DualMagnificationDSMIL(
        input_dim=args.INPUT_DIM,
        n_classes=args.NUM_CLASSES,
        tree_fusion=str(getattr(args, "DSMIL_TREE_FUSION", "cat")).lower(),
        dropout_v=float(getattr(args, "DSMIL_DROPOUT_NODE", 0.0)),
        nonlinear=_as_bool(getattr(args, "DSMIL_NON_LINEARITY", True), default=True),
        passing_v=_as_bool(getattr(args, "DSMIL_PASSING_V", False), default=False),
        fusion_alpha=float(getattr(args, "DSMIL_FUSION_ALPHA", 0.25)),
        primary_mag=str(getattr(args, "DSMIL_PRIMARY_MAG", "mag6")).lower(),
        average_scores=_as_bool(getattr(args, "DSMIL_AVERAGE", False), default=False),
    ).to(device)


def _resolve_resume_path(args, save_dir):
    resume_path = getattr(args, "RESUME_DSMIL", None)
    if resume_path:
        return _resolve_path(resume_path)
    return os.path.join(save_dir, "best_model_dsmil.pth")


def evaluate(model, loader_mag1, loader_mag6, device, num_classes):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_features = []

    with torch.no_grad():
        for data_mag1, data_mag6 in zip(loader_mag1, loader_mag6):
            data_mag1 = data_mag1.to(device)
            labels = data_mag1.label.view(-1)
            _check_label_range(labels, num_classes)

            if _valid_mag6(data_mag6):
                data_mag6 = data_mag6.to(device)
            else:
                data_mag6 = None

            with autocast(enabled=device.type == "cuda"):
                _, _, y_prob, y_hat, results_dict = model(data_mag1, data_mag6, return_features=True)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(y_hat.view(-1).cpu().numpy())
            all_probs.extend(y_prob.cpu().numpy())
            if "features" in results_dict:
                all_features.append(results_dict["features"].detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    feature_array = np.concatenate(all_features, axis=0) if all_features else np.empty((0, 0))
    return acc, prec, rec, f1, all_labels, all_preds, all_probs, feature_array


def main():
    args = Config()
    class_names = _class_names(args)
    device = args.DEVICE

    save_dir = _suffix_dir(getattr(args, "ATTENTION_CSV_DIR", "result_visualization"))
    ckpt_dir = _suffix_dir(args.SAVE_DIR)
    os.makedirs(save_dir, exist_ok=True)

    loader_mag1, loader_mag6 = load_paired_data(
        train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
        train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="val",
        batch_size=1,
        handle_missing="use_single",
        use_aux_label=False,
    )

    model = _build_model(args, device)
    resume_path = _resolve_resume_path(args, ckpt_dir)
    if not os.path.exists(resume_path):
        raise ValueError(f"DSMIL checkpoint not found: {resume_path}")

    checkpoint = torch.load(resume_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    acc, prec, rec, f1, labels, preds, probs, features = evaluate(
        model,
        loader_mag1,
        loader_mag6,
        device,
        args.NUM_CLASSES,
    )

    print(
        f"DSMIL Eval - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}",
        flush=True,
    )

    plot_roc_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_dsmil", save_dir=save_dir)
    plot_pr_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_dsmil", save_dir=save_dir)
    plot_calibration_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_dsmil", save_dir=save_dir)
    print_confusion_matrix(labels, preds, num_classes=args.NUM_CLASSES)

    if features.size > 0:
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=2,
            class_names=class_names,
            type="eval_dsmil",
            save_dir=save_dir,
        )
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=3,
            class_names=class_names,
            type="eval_dsmil",
            save_dir=save_dir,
        )


if __name__ == "__main__":
    main()


