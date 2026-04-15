import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.cuda.amp import autocast

from liver_predict.utils.run_utils import PROJECT_DIR

from liver_predict.config import Config
from liver_predict.data import load_data
from liver_predict.baselines.review_gnn import ReviewMolecularProfileGNN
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


def _suffix_dir(path, suffix="_review_gnn"):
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
            "Please keep them consistent before evaluating Review GNN."
        )
    return list(class_names)


def _build_model(args, device):
    return ReviewMolecularProfileGNN(
        input_dim=args.INPUT_DIM,
        hidden_dim=int(getattr(args, "REVIEW_GNN_HIDDEN_DIM", 256)),
        num_classes=args.NUM_CLASSES,
        topk=int(getattr(args, "REVIEW_GNN_TOPK", 20)),
        dropout=float(getattr(args, "REVIEW_GNN_DROPOUT", 0.5)),
    ).to(device)


def _resolve_resume_path(args, save_dir):
    resume_path = getattr(args, "RESUME_REVIEW_GNN", None)
    if resume_path:
        return _resolve_path(resume_path)
    return os.path.join(save_dir, "best_model_review_gnn.pth")


def _check_label_range(labels, num_classes):
    label_min = int(labels.min().item())
    label_max = int(labels.max().item())
    if label_min < 0 or label_max >= num_classes:
        raise ValueError(
            f"Label out of range for Review GNN: min={label_min}, max={label_max}, num_classes={num_classes}"
        )


def _sanitize_probabilities(prob_array, num_classes):
    probs = np.asarray(prob_array, dtype=np.float64)
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    probs = np.clip(probs, 0.0, None)

    row_sums = probs.sum(axis=1, keepdims=True)
    invalid_rows = np.squeeze(row_sums <= 0.0, axis=1)
    if np.any(invalid_rows):
        probs[invalid_rows] = 1.0 / float(num_classes)
        row_sums[invalid_rows] = 1.0

    return probs / row_sums


def evaluate(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_features = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            labels = data.label.view(-1)
            _check_label_range(labels, model.num_classes)

            with autocast(enabled=device.type == "cuda"):
                _, y_prob, y_hat, results_dict = model(data, return_features=True)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(y_hat.view(-1).cpu().numpy())
            all_probs.extend(y_prob.cpu().numpy())
            if "features" in results_dict:
                all_features.append(results_dict["features"].detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    prob_array = _sanitize_probabilities(all_probs, model.num_classes) if all_probs else np.empty((0, model.num_classes))
    feature_array = np.concatenate(all_features, axis=0) if all_features else np.empty((0, 0))
    if feature_array.size > 0:
        feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=1e6, neginf=-1e6)
    return acc, prec, rec, f1, all_labels, all_preds, prob_array, feature_array


def main():
    args = Config()
    class_names = _class_names(args)
    device = args.DEVICE

    save_dir = _suffix_dir(getattr(args, "ATTENTION_CSV_DIR", "result_visualization"))
    ckpt_dir = _suffix_dir(args.SAVE_DIR)
    os.makedirs(save_dir, exist_ok=True)

    batch_size = int(getattr(args, "REVIEW_GNN_BATCH_SIZE", getattr(args, "BATCH_SIZE", 8)))
    loader = load_data(
        root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="val",
        batch_size=batch_size,
        use_aux_label=False,
    )

    model = _build_model(args, device)
    resume_path = _resolve_resume_path(args, ckpt_dir)
    if not os.path.exists(resume_path):
        raise ValueError(f"Review GNN checkpoint not found: {resume_path}")

    checkpoint = torch.load(resume_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    acc, prec, rec, f1, labels, preds, probs, features = evaluate(model, loader, device)

    print(
        f"Review GNN Eval - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}",
        flush=True,
    )

    plot_roc_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_review_gnn", save_dir=save_dir)
    plot_pr_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_review_gnn", save_dir=save_dir)
    plot_calibration_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_review_gnn", save_dir=save_dir)
    print_confusion_matrix(labels, preds, num_classes=args.NUM_CLASSES)

    if features.size > 0 and features.shape[0] > 2:
        perplexity = min(30, features.shape[0] - 1)
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=2,
            class_names=class_names,
            type="eval_review_gnn",
            save_dir=save_dir,
            perplexity=perplexity,
        )
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=3,
            class_names=class_names,
            type="eval_review_gnn",
            save_dir=save_dir,
            perplexity=perplexity,
        )


if __name__ == "__main__":
    main()


