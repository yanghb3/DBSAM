import argparse
import csv
import os
import json

import numpy as np
import torch
from torch.cuda.amp import autocast
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from liver_predict.config import Config
from liver_predict.data import load_paired_data, load_data
from liver_predict.model import WSIDualMagnificationModel, WSIModel
from liver_predict.utils.run_utils import (
    assign_run_to_config,
    resolve_eval_dir,
    resolve_project_path,
    resolve_run_dir,
)
from liver_predict.utils.temperature_utils import apply_temperature, load_temperature
from liver_predict.utils.visualization import (
    plot_roc_curve,
    plot_pr_curve,
    plot_calibration_curve,
    plot_dim_reduction,
    plot_dim_reduction_3d_interactive,
    print_confusion_matrix,
)


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve_output_dir(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _extract_sample_wsi_dirs(data, batch_size):
    wsi_dirs = getattr(data, "wsi_dir", None)
    if isinstance(wsi_dirs, (list, tuple)):
        names = [str(item) for item in wsi_dirs]
        if len(names) >= batch_size:
            return names[:batch_size]
        if len(names) == 1:
            return names * batch_size
        return names + [names[-1]] * max(0, batch_size - len(names))
    if wsi_dirs is None:
        return [None] * batch_size
    return [str(wsi_dirs)] * batch_size


def _append_cross_attention_records(records, data, cross_attn_info):
    if not cross_attn_info:
        return
    gnn_from_trans = cross_attn_info.get("gnn_from_trans")
    trans_from_gnn = cross_attn_info.get("trans_from_gnn")
    if gnn_from_trans is None or trans_from_gnn is None:
        return

    if hasattr(gnn_from_trans, "detach"):
        gnn_from_trans = gnn_from_trans.detach().cpu().numpy()
    else:
        gnn_from_trans = np.asarray(gnn_from_trans)
    if hasattr(trans_from_gnn, "detach"):
        trans_from_gnn = trans_from_gnn.detach().cpu().numpy()
    else:
        trans_from_gnn = np.asarray(trans_from_gnn)

    batch_size = int(gnn_from_trans.shape[0])
    wsi_dirs = _extract_sample_wsi_dirs(data, batch_size)

    for graph_idx in range(batch_size):
        for direction, matrix in (
            ("gnn_from_trans", gnn_from_trans[graph_idx]),
            ("trans_from_gnn", trans_from_gnn[graph_idx]),
        ):
            row = {
                "wsi_dir": wsi_dirs[graph_idx],
                "graph_index": graph_idx,
                "direction": direction,
                "num_query_tokens": int(matrix.shape[0]),
                "num_key_tokens": int(matrix.shape[1]),
                "attention_matrix_json": json.dumps(matrix.tolist(), ensure_ascii=False),
            }
            for query_idx in range(matrix.shape[0]):
                for key_idx in range(matrix.shape[1]):
                    row[f"attn_q{query_idx}_k{key_idx}"] = float(matrix[query_idx, key_idx])
            records.append(row)


def _save_cross_attention_csv(records, output_path):
    if not records:
        return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = list(records[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def evaluate(
    model,
    data_loader_mag1,
    data_loader_mag6,
    device,
    model_type,
    temperature=1.0,
    save_attention=False,
    cross_attention_csv_path=None,
):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_features = []
    cross_attention_records = []

    with torch.no_grad():
        if model_type == "dual":
            for data_mag1, data_mag6 in zip(data_loader_mag1, data_loader_mag6):
                data_mag1 = data_mag1.to(device)

                with autocast():
                    if data_mag6 is not None and not torch.all(data_mag6.x == 0):
                        data_mag6 = data_mag6.to(device)
                        outputs = model(data_mag1, data_mag6, return_attention=save_attention)
                    else:
                        outputs = model(data_mag1, None, return_attention=save_attention)

                if save_attention:
                    logits, _, fused_gnn, fused_trans, attn_info = outputs
                else:
                    logits, _, fused_gnn, fused_trans = outputs

                logits = apply_temperature(logits, temperature)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                all_labels.extend(data_mag1.label.view(-1).cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_features.append(torch.cat([fused_gnn, fused_trans], dim=1).detach().cpu().numpy())
                if save_attention and attn_info is not None and "cross" in attn_info:
                    _append_cross_attention_records(
                        cross_attention_records,
                        data_mag1,
                        attn_info["cross"],
                    )
        else:
            for data in data_loader_mag1:
                data = data.to(device)

                with autocast():
                    outputs = model(data, return_attention=save_attention)

                if save_attention:
                    logits, _, gnn_global, trans_global, attn_info = outputs
                else:
                    logits, _, gnn_global, trans_global = outputs

                logits = apply_temperature(logits, temperature)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                all_labels.extend(data.label.view(-1).cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_features.append(torch.cat([gnn_global, trans_global], dim=1).detach().cpu().numpy())
                if save_attention and attn_info is not None and "cross" in attn_info:
                    _append_cross_attention_records(
                        cross_attention_records,
                        data,
                        attn_info["cross"],
                    )

    if save_attention:
        if cross_attention_csv_path is None:
            raise ValueError("cross_attention_csv_path must be provided when save_attention=True.")
        _save_cross_attention_csv(cross_attention_records, cross_attention_csv_path)

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted"
    )

    features = np.concatenate(all_features, axis=0) if all_features else np.empty((0, 0))
    return accuracy, precision, recall, f1, all_labels, all_preds, all_probs, features


def run_evaluation(config=None, checkpoint_path=None):
    args = config if config is not None else Config()
    device = args.DEVICE
    use_aux_label = getattr(args, "USE_AUX_LABEL", True)

    checkpoint_value = checkpoint_path or args.RESUME
    if not checkpoint_value:
        raise ValueError("Config.RESUME must point to a trained checkpoint for evaluation.")
    checkpoint_path = resolve_project_path(checkpoint_value)
    if checkpoint_path is None:
        raise ValueError("Failed to resolve Config.RESUME to a checkpoint path.")
    args.RESUME = str(checkpoint_path)

    run_dir = resolve_run_dir(config=args, checkpoint_path=checkpoint_path)
    if run_dir is not None:
        assign_run_to_config(args, run_dir)
    save_dir = str(resolve_eval_dir(config=args, checkpoint_path=checkpoint_path, run_dir=run_dir))
    os.makedirs(save_dir, exist_ok=True)

    if args.MODEL_TYPE == "dual":
        loader_mag1, loader_mag6 = load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type="val",
            batch_size=args.BATCH_SIZE,
            handle_missing="use_single",
            use_aux_label=use_aux_label,
        )
    else:
        loader_mag1 = load_data(
            root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type="val",
            batch_size=args.BATCH_SIZE,
            use_aux_label=use_aux_label,
        )
        loader_mag6 = None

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

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    temperature, temperature_path = load_temperature(args)
    if temperature_path is not None and temperature_path.exists():
        print(f"Using temperature scaling: T={temperature:.6f} from {temperature_path}", flush=True)
    else:
        print("Using raw logits without temperature scaling.", flush=True)

    acc, prec, rec, f1, labels, preds, probs, features = evaluate(
        model,
        loader_mag1,
        loader_mag6,
        device,
        model_type=args.MODEL_TYPE,
        temperature=temperature,
        save_attention=getattr(args, "SAVE_ATTENTION", True),
        cross_attention_csv_path=os.path.join(save_dir, "eval_graph_cross_attention.csv"),
    )

    class_names = getattr(args, "CLASSNAME", getattr(args, "CLASS_NAMES", None))
    if class_names is None:
        class_names = [str(i) for i in range(args.NUM_CLASSES)]

    print(
        f"Eval - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}",
        flush=True,
    )

    plot_roc_curve(labels, probs, args.NUM_CLASSES, class_names, "eval", save_dir=save_dir)
    plot_pr_curve(labels, probs, args.NUM_CLASSES, class_names, "eval", save_dir=save_dir)
    plot_calibration_curve(labels, probs, args.NUM_CLASSES, class_names, "eval", save_dir=save_dir)
    print_confusion_matrix(labels, preds, num_classes=args.NUM_CLASSES)

    with open(os.path.join(save_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "temperature_path": str(temperature_path) if temperature_path is not None else None,
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "num_samples": int(len(labels)),
                "class_names": class_names,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if features.size > 0:
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=2,
            class_names=class_names,
            type="eval",
            save_dir=save_dir,
        )
        plot_dim_reduction(
            features,
            labels=np.array(labels),
            method="tsne",
            n_components=3,
            class_names=class_names,
            type="eval",
            save_dir=save_dir,
        )
        plot_dim_reduction_3d_interactive(
            features,
            labels=np.array(labels),
            method="tsne",
            class_names=class_names,
            type="eval",
            save_dir=save_dir,
        )

    return {
        "checkpoint": str(checkpoint_path),
        "save_dir": save_dir,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path. Defaults to Config.RESUME.",
    )
    args_cli = parser.parse_args(argv)
    run_evaluation(checkpoint_path=args_cli.checkpoint)


if __name__ == "__main__":
    main()



