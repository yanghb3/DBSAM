import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast

from liver_predict.config import Config
from liver_predict.data import load_data, load_paired_data
from liver_predict.model import WSIDualMagnificationModel, WSIModel
from liver_predict.utils.run_utils import PROJECT_DIR, assign_run_to_config, resolve_artifact_dir, resolve_project_path, resolve_run_dir
from liver_predict.utils.temperature_utils import apply_temperature, resolve_temperature_path



def _resolve_output_dir(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _build_model(args, device):
    if args.MODEL_TYPE == "dual":
        return WSIDualMagnificationModel(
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
    return WSIModel(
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


def _build_loaders(args, device):
    use_aux_label = getattr(args, "USE_AUX_LABEL", True)
    if args.MODEL_TYPE == "dual":
        return load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type="val",
            batch_size=args.BATCH_SIZE,
            handle_missing="use_single",
            use_aux_label=use_aux_label,
        )
    return load_data(
        root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="val",
        batch_size=args.BATCH_SIZE,
        use_aux_label=use_aux_label,
    ), None


@torch.no_grad()
def _collect_logits_and_labels(model, loader_mag1, loader_mag6, device, model_type):
    model.eval()
    all_logits = []
    all_labels = []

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
            labels = data_mag1.label.view(-1)
        else:
            data = batch.to(device)
            with autocast(enabled=device.type == "cuda"):
                logits, _, _, _ = model(data)
            labels = data.label.view(-1)

        all_logits.append(logits.detach())
        all_labels.append(labels.detach())

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def _compute_top_label_bins(confidences, correct, num_bins):
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    rows = []
    total = len(confidences)
    ece = 0.0
    mce = 0.0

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
        gap = accuracy - avg_conf
        rows.append(
            {
                "bin_index": idx,
                "bin_left": left,
                "bin_right": right,
                "count": count,
                "avg_confidence": avg_conf,
                "accuracy": accuracy,
                "gap": gap,
            }
        )
        ece += (count / total) * abs(gap)
        mce = max(mce, abs(gap))

    return rows, float(ece), float(mce)


def _compute_metrics(logits, labels, temperature=1.0, num_bins=10):
    scaled_logits = apply_temperature(logits, temperature)
    probs = torch.softmax(scaled_logits, dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy()
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels_np).astype(np.float64)
    confidences = np.max(probs, axis=1)

    criterion = nn.CrossEntropyLoss()
    nll = float(criterion(scaled_logits, labels).item())
    bin_rows, ece, mce = _compute_top_label_bins(confidences, correct, num_bins)

    return {
        "probs": probs,
        "preds": preds,
        "correct": correct,
        "confidences": confidences,
        "accuracy": float(correct.mean()),
        "nll": nll,
        "ece_top_label": ece,
        "mce_top_label": mce,
        "bin_rows": bin_rows,
    }


def _fit_temperature(logits, labels, max_iter=50):
    if logits.ndim != 2:
        raise ValueError("logits must be [N, C]")

    log_temperature = torch.nn.Parameter(torch.zeros(1, device=logits.device))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature).detach().cpu().item())


def _plot_reliability_comparison(before_rows, after_rows, out_path):
    plt.figure(figsize=(7.5, 6))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")

    def plot_rows(rows, color, label):
        xs = [row["avg_confidence"] for row in rows if row["count"] > 0]
        ys = [row["accuracy"] for row in rows if row["count"] > 0]
        if xs:
            plt.plot(xs, ys, marker="o", linewidth=1.8, color=color, label=label)

    plot_rows(before_rows, "#d62728", "Before scaling")
    plot_rows(after_rows, "#1f77b4", "After scaling")

    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xlabel("Average Max Softmax Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title("Top-Label Reliability Before / After Temperature Scaling")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _save_bin_rows(rows, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["bin_index", "bin_left", "bin_right", "count", "avg_confidence", "accuracy", "gap"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit a scalar temperature on the validation split.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to Config.RESUME.")
    parser.add_argument("--temperature-path", default=None, help="Where to save the fitted temperature JSON.")
    parser.add_argument("--save-dir", default=None, help="Directory for temperature-scaling diagnostics.")
    parser.add_argument("--num-bins", type=int, default=10, help="Number of bins for reliability metrics.")
    parser.add_argument("--max-iter", type=int, default=50, help="LBFGS iterations for fitting temperature.")
    args_cli = parser.parse_args(argv)

    cfg = Config()
    device = cfg.DEVICE
    checkpoint_path = resolve_project_path(args_cli.checkpoint or cfg.RESUME)
    if checkpoint_path is None:
        raise ValueError("Checkpoint path is required. Set Config.RESUME or pass --checkpoint.")
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    cfg.RESUME = str(checkpoint_path)
    if run_dir is not None:
        assign_run_to_config(cfg, run_dir)

    temperature_path = resolve_temperature_path(config=cfg, temperature_path=args_cli.temperature_path)
    save_dir = _resolve_output_dir(args_cli.save_dir) if args_cli.save_dir else str(
        resolve_artifact_dir(
            "temperature_scaling",
            config=cfg,
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            fallback=os.path.join(getattr(cfg, "ATTENTION_CSV_DIR", "result_visualization"), "temperature_scaling"),
        )
    )
    os.makedirs(save_dir, exist_ok=True)
    temperature_path.parent.mkdir(parents=True, exist_ok=True)

    loader_mag1, loader_mag6 = _build_loaders(cfg, device)
    model = _build_model(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits, labels = _collect_logits_and_labels(model, loader_mag1, loader_mag6, device, cfg.MODEL_TYPE)
    before = _compute_metrics(logits, labels, temperature=1.0, num_bins=args_cli.num_bins)
    temperature = _fit_temperature(logits, labels, max_iter=args_cli.max_iter)
    after = _compute_metrics(logits, labels, temperature=temperature, num_bins=args_cli.num_bins)

    payload = {
        "checkpoint": str(checkpoint_path),
        "temperature_path": str(temperature_path),
        "temperature": temperature,
        "num_samples": int(labels.numel()),
        "before": {
            "accuracy": before["accuracy"],
            "nll": before["nll"],
            "ece_top_label": before["ece_top_label"],
            "mce_top_label": before["mce_top_label"],
        },
        "after": {
            "accuracy": after["accuracy"],
            "nll": after["nll"],
            "ece_top_label": after["ece_top_label"],
            "mce_top_label": after["mce_top_label"],
        },
    }

    with temperature_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(os.path.join(save_dir, "temperature_scaling_summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    _save_bin_rows(before["bin_rows"], os.path.join(save_dir, "top_label_bins_before.csv"))
    _save_bin_rows(after["bin_rows"], os.path.join(save_dir, "top_label_bins_after.csv"))
    _plot_reliability_comparison(
        before["bin_rows"],
        after["bin_rows"],
        os.path.join(save_dir, "top_label_reliability_before_after.png"),
    )

    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved temperature to: {temperature_path}", flush=True)
    print(f"Saved diagnostics to: {save_dir}", flush=True)


if __name__ == "__main__":
    main()




