import argparse
import csv
import json
import math
import os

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


def _build_loaders(args, device, split):
    use_aux_label = getattr(args, "USE_AUX_LABEL", True)
    if args.MODEL_TYPE == "dual":
        return load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR if split == "val" else args.TRAIN_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR if split == "val" else args.TRAIN6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type=split,
            batch_size=args.BATCH_SIZE,
            handle_missing="use_single",
            use_aux_label=use_aux_label,
        )
    return load_data(
        root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR if split == "val" else args.TRAIN_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type=split,
        batch_size=args.BATCH_SIZE,
        use_aux_label=use_aux_label,
    ), None


def _extract_sample_names(data, batch_size):
    wsi_dirs = getattr(data, "wsi_dir", None)
    if isinstance(wsi_dirs, (list, tuple)):
        names = [os.path.basename(str(item)) for item in wsi_dirs]
        if len(names) == batch_size:
            return names
        if len(names) == 1:
            return names * batch_size
        return names[:batch_size]
    if wsi_dirs is None:
        return [f"sample_{idx}" for idx in range(batch_size)]
    return [os.path.basename(str(wsi_dirs)) for _ in range(batch_size)]


def _compute_entropy(prob_row):
    prob_row = np.asarray(prob_row, dtype=np.float64)
    eps = 1e-12
    return float(-(prob_row * np.log(prob_row + eps)).sum() / math.log(len(prob_row)))


@torch.no_grad()
def _collect_rows(model, loader_mag1, loader_mag6, device, model_type, class_names, temperature):
    model.eval()
    rows = []

    if model_type == "dual":
        iterator = zip(loader_mag1, loader_mag6)
    else:
        iterator = loader_mag1

    for batch in iterator:
        if model_type == "dual":
            data_mag1, data_mag6 = batch
            batch_size = int(data_mag1.label.view(-1).numel())
            sample_names = _extract_sample_names(data_mag1, batch_size)
            labels = data_mag1.label.view(-1).cpu().numpy()
            data_mag1 = data_mag1.to(device)
            with autocast(enabled=device.type == "cuda"):
                if data_mag6 is not None and not torch.all(data_mag6.x == 0):
                    data_mag6 = data_mag6.to(device)
                    logits, _, _, _ = model(data_mag1, data_mag6)
                else:
                    logits, _, _, _ = model(data_mag1, None)
        else:
            data = batch
            batch_size = int(data.label.view(-1).numel())
            sample_names = _extract_sample_names(data, batch_size)
            labels = data.label.view(-1).cpu().numpy()
            data = data.to(device)
            with autocast(enabled=device.type == "cuda"):
                logits, _, _, _ = model(data)

        raw_probs = torch.softmax(logits, dim=1).cpu().numpy()
        calibrated_logits = apply_temperature(logits, temperature)
        calibrated_probs = torch.softmax(calibrated_logits, dim=1).cpu().numpy()

        for idx in range(batch_size):
            raw_prob_row = raw_probs[idx]
            calibrated_prob_row = calibrated_probs[idx]
            raw_pred = int(np.argmax(raw_prob_row))
            calibrated_pred = int(np.argmax(calibrated_prob_row))
            raw_sorted = np.sort(raw_prob_row)
            cal_sorted = np.sort(calibrated_prob_row)
            row = {
                "wsi_name": sample_names[idx],
                "true_index": int(labels[idx]),
                "true_label": class_names[int(labels[idx])],
                "raw_pred_index": raw_pred,
                "raw_pred_label": class_names[raw_pred],
                "calibrated_pred_index": calibrated_pred,
                "calibrated_pred_label": class_names[calibrated_pred],
                "raw_confidence": float(raw_prob_row[raw_pred]),
                "calibrated_confidence": float(calibrated_prob_row[calibrated_pred]),
                "raw_margin": float(raw_sorted[-1] - raw_sorted[-2]) if len(raw_sorted) > 1 else float(raw_sorted[-1]),
                "calibrated_margin": float(cal_sorted[-1] - cal_sorted[-2]) if len(cal_sorted) > 1 else float(cal_sorted[-1]),
                "raw_entropy": _compute_entropy(raw_prob_row),
                "calibrated_entropy": _compute_entropy(calibrated_prob_row),
                "raw_correct": int(raw_pred == int(labels[idx])),
                "calibrated_correct": int(calibrated_pred == int(labels[idx])),
                "raw_probs_json": json.dumps(raw_prob_row.tolist(), ensure_ascii=False),
                "calibrated_probs_json": json.dumps(calibrated_prob_row.tolist(), ensure_ascii=False),
            }
            rows.append(row)

    return rows


def _write_csv(rows, out_path, fieldnames):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_confusions(rows):
    summary = {}
    for row in rows:
        key = (row["true_label"], row["calibrated_pred_label"])
        item = summary.setdefault(
            key,
            {
                "true_label": row["true_label"],
                "pred_label": row["calibrated_pred_label"],
                "count": 0,
                "mean_calibrated_confidence": 0.0,
                "max_calibrated_confidence": 0.0,
                "examples": [],
            },
        )
        item["count"] += 1
        item["mean_calibrated_confidence"] += row["calibrated_confidence"]
        item["max_calibrated_confidence"] = max(item["max_calibrated_confidence"], row["calibrated_confidence"])
        if len(item["examples"]) < 5:
            item["examples"].append(row["wsi_name"])

    results = []
    for item in summary.values():
        item["mean_calibrated_confidence"] /= max(1, item["count"])
        item["examples"] = " | ".join(item["examples"])
        results.append(item)
    results.sort(key=lambda x: (-x["count"], -x["mean_calibrated_confidence"], x["true_label"], x["pred_label"]))
    return results


def main():
    parser = argparse.ArgumentParser(description="Export high-confidence validation errors.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to Config.RESUME.")
    parser.add_argument("--temperature-path", default=None, help="Temperature JSON path. Defaults to checkpoint-adjacent file.")
    parser.add_argument("--save-dir", default=None, help="Output directory. Defaults to ATTENTION_CSV_DIR/high_confidence_errors.")
    parser.add_argument("--split", choices=["train", "val"], default="val", help="Dataset split to export.")
    parser.add_argument("--top-k", type=int, default=50, help="Number of highest-confidence errors to export separately.")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="Minimum calibrated confidence threshold for exported errors.")
    args_cli = parser.parse_args()

    cfg = Config()
    device = cfg.DEVICE
    checkpoint_path = resolve_project_path(args_cli.checkpoint or cfg.RESUME)
    if checkpoint_path is None:
        raise ValueError("Checkpoint path is required. Set Config.RESUME or pass --checkpoint.")
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    cfg.RESUME = str(checkpoint_path)
    if run_dir is not None:
        assign_run_to_config(cfg, run_dir)

    if args_cli.save_dir:
        save_dir = _resolve_output_dir(args_cli.save_dir)
    else:
        save_dir = str(
            resolve_artifact_dir(
                "high_confidence_errors",
                config=cfg,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                fallback=os.path.join(getattr(cfg, "ATTENTION_CSV_DIR", "result_visualization"), "high_confidence_errors"),
            )
        )
    os.makedirs(save_dir, exist_ok=True)

    class_names = _prepare_class_names(getattr(cfg, "CLASSNAME", getattr(cfg, "CLASS_NAMES", None)), cfg.NUM_CLASSES)
    loader_mag1, loader_mag6 = _build_loaders(cfg, device, args_cli.split)
    model = _build_model(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    temperature, temperature_path = load_temperature(cfg, temperature_path=args_cli.temperature_path)
    if temperature_path is not None and temperature_path.exists():
        print(f"Using temperature scaling: T={temperature:.6f} from {temperature_path}", flush=True)
    else:
        print("Using raw logits without temperature scaling.", flush=True)

    rows = _collect_rows(model, loader_mag1, loader_mag6, device, cfg.MODEL_TYPE, class_names, temperature)
    error_rows = [
        row for row in rows
        if row["calibrated_correct"] == 0 and row["calibrated_confidence"] >= args_cli.min_confidence
    ]
    error_rows.sort(key=lambda row: (-row["calibrated_confidence"], -row["calibrated_margin"], row["wsi_name"]))
    top_k_rows = error_rows[: max(0, int(args_cli.top_k))]
    confusion_rows = _summarize_confusions(error_rows)

    fieldnames = [
        "wsi_name",
        "true_index",
        "true_label",
        "raw_pred_index",
        "raw_pred_label",
        "calibrated_pred_index",
        "calibrated_pred_label",
        "raw_confidence",
        "calibrated_confidence",
        "raw_margin",
        "calibrated_margin",
        "raw_entropy",
        "calibrated_entropy",
        "raw_correct",
        "calibrated_correct",
        "raw_probs_json",
        "calibrated_probs_json",
    ]

    _write_csv(error_rows, os.path.join(save_dir, f"{args_cli.split}_errors_all.csv"), fieldnames)
    _write_csv(top_k_rows, os.path.join(save_dir, f"{args_cli.split}_errors_top{args_cli.top_k}.csv"), fieldnames)
    _write_csv(
        confusion_rows,
        os.path.join(save_dir, f"{args_cli.split}_confusion_summary.csv"),
        ["true_label", "pred_label", "count", "mean_calibrated_confidence", "max_calibrated_confidence", "examples"],
    )

    summary = {
        "checkpoint": str(checkpoint_path),
        "temperature": float(temperature),
        "temperature_path": str(temperature_path) if temperature_path is not None else None,
        "split": args_cli.split,
        "num_samples": int(len(rows)),
        "num_errors": int(len(error_rows)),
        "top_k": int(args_cli.top_k),
        "min_confidence": float(args_cli.min_confidence),
        "highest_error_confidence": float(error_rows[0]["calibrated_confidence"]) if error_rows else None,
        "mean_error_confidence": float(np.mean([row["calibrated_confidence"] for row in error_rows])) if error_rows else None,
    }
    with open(os.path.join(save_dir, f"{args_cli.split}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved error exports to: {save_dir}", flush=True)


if __name__ == "__main__":
    main()



