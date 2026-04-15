import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.cuda.amp import autocast

from liver_predict.utils.run_utils import PROJECT_DIR

from liver_predict.config import Config
from liver_predict.data import load_data
from liver_predict.baselines.clam import CLAM_MB, CLAM_SB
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


def _suffix_dir(path, suffix="_clam"):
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
            "Please keep them consistent before evaluating CLAM."
        )
    return list(class_names)


def _build_model(args, device):
    model_cls = CLAM_MB if args.NUM_CLASSES > 2 else CLAM_SB
    return model_cls(
        gate=True,
        size_arg="small",
        dropout=0.25,
        k_sample=8,
        n_classes=args.NUM_CLASSES,
        subtyping=args.NUM_CLASSES > 2,
        embed_dim=args.INPUT_DIM,
    ).to(device)


def _resolve_resume_path(args, save_dir):
    resume_path = getattr(args, "RESUME_CLAM", None)
    if resume_path:
        return _resolve_path(resume_path)
    return os.path.join(save_dir, "best_model_clam.pth")


def _check_label_range(labels, num_classes):
    label_min = int(labels.min().item())
    label_max = int(labels.max().item())
    if label_min < 0 or label_max >= num_classes:
        raise ValueError(
            f"Label out of range for CLAM: min={label_min}, max={label_max}, num_classes={num_classes}"
        )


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
            _check_label_range(labels, model.n_classes)

            with autocast(enabled=device.type == "cuda"):
                logits, y_prob, y_hat, _, results_dict = model(
                    data.x,
                    label=labels,
                    instance_eval=False,
                    return_features=True,
                )

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(y_hat.view(-1).cpu().numpy())
            all_probs.extend(y_prob.cpu().numpy())
            if "features" in results_dict:
                features = results_dict["features"].detach().cpu().numpy()
                all_features.append(features.reshape(features.shape[0], -1))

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

    loader = load_data(
        root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="val",
        batch_size=1,
        use_aux_label=False,
    )

    model = _build_model(args, device)
    resume_path = _resolve_resume_path(args, ckpt_dir)
    if not os.path.exists(resume_path):
        raise ValueError(f"CLAM checkpoint not found: {resume_path}")

    checkpoint = torch.load(resume_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    acc, prec, rec, f1, labels, preds, probs, features = evaluate(model, loader, device)

    print(
        f"CLAM Eval - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}",
        flush=True,
    )

    plot_roc_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_clam", save_dir=save_dir)
    plot_pr_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_clam", save_dir=save_dir)
    plot_calibration_curve(labels, probs, args.NUM_CLASSES, class_names, "eval_clam", save_dir=save_dir)
    print_confusion_matrix(labels, preds, num_classes=args.NUM_CLASSES)

    if features.size > 0:
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=2,
            class_names=class_names,
            type="eval_clam",
            save_dir=save_dir,
        )
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=3,
            class_names=class_names,
            type="eval_clam",
            save_dir=save_dir,
        )


if __name__ == "__main__":
    main()


