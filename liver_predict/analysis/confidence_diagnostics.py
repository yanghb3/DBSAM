import argparse
import csv
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.cuda.amp import autocast

from liver_predict.config import Config
from liver_predict.data import load_data, load_paired_data
from liver_predict.model import WSIDualMagnificationModel, WSIModel
from liver_predict.utils.run_utils import PROJECT_DIR, assign_run_to_config, resolve_artifact_dir, resolve_project_path, resolve_run_dir
from liver_predict.utils.temperature_utils import apply_temperature, load_temperature



def _resolve_output_dir(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _prepare_class_names(class_names, num_classes):
    if class_names is None:
        return [str(i) for i in range(num_classes)]
    class_names = list(class_names)
    if len(class_names) < num_classes:
        class_names.extend(str(i) for i in range(len(class_names), num_classes))
    return class_names


def _build_model(args, device):
    if args.MODEL_TYPE == "dual":
        model = WSIDualMagnificationModel(
            input_dim=args.INPUT_DIM,
            pe_dim=args.PE_DIM,
            hidden_dim=args.HIDDEN_DIM,
            heads=args.HEADS,
            num_classes=args.NUM_CLASSES,
            num_heads=args.NUM_HEADS,
            fusion_type=args.FUSION_TYPE,
            use_aux_task=args.USE_AUX_TASK,
            aux_num_classes=args.AUX_NUM_CLASSES,
            use_graph_cross_attention=getattr(args, "USE_GRAPH_CROSS_ATTENTION", True),
            cross_attention_tokens=getattr(args, "CROSS_ATTENTION_TOKENS", 4),
            cross_attention_heads=getattr(args, "CROSS_ATTENTION_HEADS", 4),
        ).to(device)
    else:
        model = WSIModel(
            input_dim=args.INPUT_DIM,
            pe_dim=args.PE_DIM,
            hidden_dim=args.HIDDEN_DIM,
            heads=args.HEADS,
            num_classes=args.NUM_CLASSES,
            num_heads=args.NUM_HEADS,
            use_aux_task=args.USE_AUX_TASK,
            aux_num_classes=args.AUX_NUM_CLASSES,
            use_graph_cross_attention=getattr(args, "USE_GRAPH_CROSS_ATTENTION", True),
            cross_attention_tokens=getattr(args, "CROSS_ATTENTION_TOKENS", 4),
            cross_attention_heads=getattr(args, "CROSS_ATTENTION_HEADS", 4),
        ).to(device)
    return model


def _build_loaders(args, device, split):
    use_aux_label = getattr(args, "USE_AUX_LABEL", True)
    if args.MODEL_TYPE == "dual":
        loader_mag1, loader_mag6 = load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR if split == "val" else args.TRAIN_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR if split == "val" else args.TRAIN6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type=split,
            batch_size=args.BATCH_SIZE,
            handle_missing="use_single",
            use_aux_label=use_aux_label,
        )
    else:
        loader_mag1 = load_data(
            root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR if split == "val" else args.TRAIN_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type=split,
            batch_size=args.BATCH_SIZE,
            use_aux_label=use_aux_label,
        )
        loader_mag6 = None
    return loader_mag1, loader_mag6


@torch.no_grad()
def _collect_predictions(model, loader_mag1, loader_mag6, device, model_type, temperature=1.0):
    model.eval()
    labels = []
    probs = []

    if model_type == "dual":
        iterator = zip(loader_mag1, loader_mag6)
    else:
        iterator = loader_mag1

    for batch in iterator:
        if model_type == "dual":
            data_mag1, data_mag6 = batch
            data_mag1 = data_mag1.to(device)
            with autocast(enabled=device.type == "cuda"):
                if data_mag6 is not None and not torch.all(data_mag6.x == 0):
                    data_mag6 = data_mag6.to(device)
                    logits, _, _, _ = model(data_mag1, data_mag6)
                else:
                    logits, _, _, _ = model(data_mag1, None)
            batch_labels = data_mag1.label.view(-1)
        else:
            data = batch.to(device)
            with autocast(enabled=device.type == "cuda"):
                logits, _, _, _ = model(data)
            batch_labels = data.label.view(-1)

        logits = apply_temperature(logits, temperature)
        batch_probs = torch.softmax(logits, dim=1)
        labels.extend(batch_labels.cpu().numpy().tolist())
        probs.extend(batch_probs.cpu().numpy().tolist())

    return np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float64)


def _compute_top_label_bins(confidences, correct, num_bins):
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    rows = []
    total = len(confidences)
    for idx in range(num_bins):
        left = float(bin_edges[idx])
        right = float(bin_edges[idx + 1])
        if idx == num_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin_index": idx,
                    "bin_left": left,
                    "bin_right": right,
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        avg_conf = float(confidences[mask].mean())
        accuracy = float(correct[mask].mean())
        rows.append(
            {
                "bin_index": idx,
                "bin_left": left,
                "bin_right": right,
                "count": count,
                "avg_confidence": avg_conf,
                "accuracy": accuracy,
                "gap": accuracy - avg_conf,
            }
        )

    ece = 0.0
    mce = 0.0
    for row in rows:
        if row["count"] == 0:
            continue
        gap = abs(row["gap"])
        ece += (row["count"] / total) * gap
        mce = max(mce, gap)
    return rows, float(ece), float(mce)


def _compute_summary(labels, probs, class_names, num_bins):
    eps = 1e-12
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    correct = (preds == labels).astype(np.float64)
    true_class_prob = probs[np.arange(len(labels)), labels]
    sorted_probs = np.sort(probs, axis=1)
    if probs.shape[1] > 1:
        margins = sorted_probs[:, -1] - sorted_probs[:, -2]
    else:
        margins = sorted_probs[:, -1]
    entropy = -(probs * np.log(probs + eps)).sum(axis=1) / math.log(probs.shape[1])

    bin_rows, ece, mce = _compute_top_label_bins(confidences, correct, num_bins)
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(true_class_prob + eps)))

    summary = {
        "num_samples": int(len(labels)),
        "num_classes": int(probs.shape[1]),
        "accuracy": float(correct.mean()),
        "mean_max_confidence": float(confidences.mean()),
        "mean_true_class_probability": float(true_class_prob.mean()),
        "mean_margin": float(margins.mean()),
        "mean_normalized_entropy": float(entropy.mean()),
        "ece_top_label": ece,
        "mce_top_label": mce,
        "brier_score_multiclass": brier,
        "nll": nll,
        "fraction_confidence_below_0_3": float(np.mean(confidences < 0.3)),
        "fraction_confidence_below_0_4": float(np.mean(confidences < 0.4)),
        "fraction_confidence_below_0_5": float(np.mean(confidences < 0.5)),
        "mean_confidence_correct": float(confidences[correct == 1].mean()) if np.any(correct == 1) else None,
        "mean_confidence_incorrect": float(confidences[correct == 0].mean()) if np.any(correct == 0) else None,
        "mean_entropy_correct": float(entropy[correct == 1].mean()) if np.any(correct == 1) else None,
        "mean_entropy_incorrect": float(entropy[correct == 0].mean()) if np.any(correct == 0) else None,
        "underconfident_bins": int(sum(1 for row in bin_rows if row["gap"] is not None and row["gap"] > 0)),
        "overconfident_bins": int(sum(1 for row in bin_rows if row["gap"] is not None and row["gap"] < 0)),
        "class_names": class_names,
    }

    return {
        "labels": labels,
        "preds": preds,
        "probs": probs,
        "confidences": confidences,
        "correct": correct,
        "true_class_prob": true_class_prob,
        "margins": margins,
        "entropy": entropy,
        "bin_rows": bin_rows,
        "summary": summary,
    }


def _save_bin_rows(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["bin_index", "bin_left", "bin_right", "count", "avg_confidence", "accuracy", "gap"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_top_label_reliability(bin_rows, out_path):
    xs = [row["avg_confidence"] for row in bin_rows if row["count"] > 0]
    ys = [row["accuracy"] for row in bin_rows if row["count"] > 0]
    counts = [row["count"] for row in bin_rows if row["count"] > 0]

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
    if xs:
        sizes = [30 + 170 * (count / max(counts)) for count in counts]
        plt.scatter(xs, ys, s=sizes, c="#1f77b4", alpha=0.85, label="Top-label bins")
        plt.plot(xs, ys, color="#1f77b4", linewidth=1.5, alpha=0.7)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel("Average Max Softmax Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title("Top-Label Reliability Diagram")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_confidence_histogram(confidences, correct, out_path):
    plt.figure(figsize=(7.5, 5.5))
    bins = np.linspace(0, 1, 21)
    if np.any(correct == 1):
        plt.hist(
            confidences[correct == 1],
            bins=bins,
            alpha=0.65,
            color="#2ca02c",
            label="Correct",
            density=True,
        )
    if np.any(correct == 0):
        plt.hist(
            confidences[correct == 0],
            bins=bins,
            alpha=0.65,
            color="#d62728",
            label="Incorrect",
            density=True,
        )
    plt.xlabel("Max Softmax Confidence")
    plt.ylabel("Density")
    plt.title("Confidence Histogram by Outcome")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_entropy_margin(entropy, margins, correct, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bins_entropy = np.linspace(0, 1, 21)
    bins_margin = np.linspace(0, 1, 21)

    if np.any(correct == 1):
        axes[0].hist(entropy[correct == 1], bins=bins_entropy, alpha=0.65, color="#2ca02c", label="Correct", density=True)
        axes[1].hist(margins[correct == 1], bins=bins_margin, alpha=0.65, color="#2ca02c", label="Correct", density=True)
    if np.any(correct == 0):
        axes[0].hist(entropy[correct == 0], bins=bins_entropy, alpha=0.65, color="#d62728", label="Incorrect", density=True)
        axes[1].hist(margins[correct == 0], bins=bins_margin, alpha=0.65, color="#d62728", label="Incorrect", density=True)

    axes[0].set_title("Normalized Entropy")
    axes[0].set_xlabel("Entropy")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].set_title("Top-1 / Top-2 Margin")
    axes[1].set_xlabel("Margin")
    axes[1].set_ylabel("Density")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_correct_confidence_by_class(labels, correct, confidences, class_names, out_path):
    grouped = []
    shown_names = []
    for idx, class_name in enumerate(class_names):
        mask = (labels == idx) & (correct == 1)
        if np.any(mask):
            grouped.append(confidences[mask])
            shown_names.append(class_name)

    plt.figure(figsize=(max(7, len(shown_names) * 1.4), 5.2))
    if grouped:
        plt.boxplot(grouped, labels=shown_names, showfliers=False)
        plt.ylim(0, 1.05)
    else:
        plt.text(0.5, 0.5, "No correct predictions available", ha="center", va="center")
        plt.xticks([])
        plt.yticks([])
    plt.ylabel("Max Softmax Confidence")
    plt.title("Confidence of Correct Predictions by True Class")
    plt.grid(True, axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _write_summary(summary, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Confidence diagnostics for the current classifier.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to Config.RESUME.")
    parser.add_argument("--temperature-path", default=None, help="Temperature JSON path. Defaults to checkpoint-adjacent file.")
    parser.add_argument("--save-dir", default=None, help="Output directory. Defaults to ATTENTION_CSV_DIR/confidence_diagnostics.")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="Dataset split to diagnose.")
    parser.add_argument("--num-bins", type=int, default=10, help="Number of confidence bins.")
    args_cli = parser.parse_args(argv)

    cfg = Config()
    device = cfg.DEVICE
    checkpoint_path = args_cli.checkpoint or cfg.RESUME
    if not checkpoint_path:
        raise ValueError("Checkpoint path is required. Set Config.RESUME or pass --checkpoint.")
    checkpoint_path = resolve_project_path(checkpoint_path)
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    cfg.RESUME = str(checkpoint_path)
    if run_dir is not None:
        assign_run_to_config(cfg, run_dir)

    if args_cli.save_dir:
        save_root = _resolve_output_dir(args_cli.save_dir)
    else:
        save_root = str(
            resolve_artifact_dir(
                "confidence_diagnostics",
                config=cfg,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                fallback=os.path.join(getattr(cfg, "ATTENTION_CSV_DIR", "result_visualization"), "confidence_diagnostics"),
            )
        )
    os.makedirs(save_root, exist_ok=True)

    loader_mag1, loader_mag6 = _build_loaders(cfg, device, split=args_cli.split)
    model = _build_model(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    temperature, temperature_path = load_temperature(cfg, temperature_path=args_cli.temperature_path)
    if temperature_path is not None and temperature_path.exists():
        print(f"Using temperature scaling: T={temperature:.6f} from {temperature_path}", flush=True)
    else:
        print("Using raw logits without temperature scaling.", flush=True)

    labels, probs = _collect_predictions(model, loader_mag1, loader_mag6, device, cfg.MODEL_TYPE, temperature=temperature)
    class_names = _prepare_class_names(getattr(cfg, "CLASSNAME", getattr(cfg, "CLASS_NAMES", None)), cfg.NUM_CLASSES)
    stats = _compute_summary(labels, probs, class_names, args_cli.num_bins)

    _plot_top_label_reliability(stats["bin_rows"], os.path.join(save_root, f"{args_cli.split}_top_label_reliability.png"))
    _plot_confidence_histogram(
        stats["confidences"],
        stats["correct"],
        os.path.join(save_root, f"{args_cli.split}_confidence_histogram.png"),
    )
    _plot_entropy_margin(
        stats["entropy"],
        stats["margins"],
        stats["correct"],
        os.path.join(save_root, f"{args_cli.split}_entropy_margin.png"),
    )
    _plot_correct_confidence_by_class(
        stats["labels"],
        stats["correct"],
        stats["confidences"],
        class_names,
        os.path.join(save_root, f"{args_cli.split}_correct_confidence_by_class.png"),
    )
    _write_summary(stats["summary"], os.path.join(save_root, f"{args_cli.split}_summary.json"))
    _save_bin_rows(stats["bin_rows"], os.path.join(save_root, f"{args_cli.split}_top_label_bins.csv"))

    print(f"Saved confidence diagnostics to: {save_root}", flush=True)
    print(json.dumps(stats["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()




