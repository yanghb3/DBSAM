import os
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast
from torch_geometric.data import Data

from liver_predict.config import Config
from liver_predict.data import load_data, load_paired_data
from liver_predict.model import WSIDualMagnificationModel, WSIModel
from liver_predict.utils.run_utils import resolve_artifact_dir, resolve_project_path, resolve_run_dir

DELETION_RATIOS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ATTENTION_SOURCES = ("gnn", "trans", "mean")
STRATEGIES = ("topk", "bottomk", "random")
RANDOM_REPEATS = 5
OUTPUT_DIR = "explain_perturbation"
SEED = 42


def is_valid_graph(data):
    return data is not None and hasattr(data, "x") and data.x.numel() > 0 and not torch.all(data.x == 0)


def build_model(args, device):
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
    checkpoint = torch.load(args.RESUME, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def build_loaders(args, device):
    use_aux_label = getattr(args, "USE_AUX_LABEL", True)
    if args.MODEL_TYPE == "dual":
        loader_mag1, loader_mag6 = load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type="val",
            batch_size=1,
            handle_missing="use_single",
            use_aux_label=use_aux_label,
        )
    else:
        loader_mag1 = load_data(
            root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type="val",
            batch_size=1,
            use_aux_label=use_aux_label,
        )
        loader_mag6 = None
    return loader_mag1, loader_mag6


def run_forward(model, model_type, device, data_mag1, data_mag6=None, return_attention=False):
    with torch.no_grad():
        with autocast():
            if model_type == "dual":
                data_mag1_device = data_mag1.to(device)
                if is_valid_graph(data_mag6):
                    data_mag6_device = data_mag6.to(device)
                    return model(data_mag1_device, data_mag6_device, return_attention=return_attention)
                return model(data_mag1_device, None, return_attention=return_attention)
            data_device = data_mag1.to(device)
            return model(data_device, return_attention=return_attention)


def extract_attention(attn_info, model_type, branch, source):
    if model_type == "dual":
        branch_info = attn_info[branch]
        gnn = branch_info["gnn"].detach().cpu().numpy().reshape(-1)
        trans = branch_info["trans"].detach().cpu().numpy().reshape(-1)
    else:
        gnn = attn_info["gnn"].detach().cpu().numpy().reshape(-1)
        trans = attn_info["trans"].detach().cpu().numpy().reshape(-1)

    if source == "gnn":
        return gnn
    if source == "trans":
        return trans
    if source == "mean":
        return 0.5 * (gnn + trans)
    raise ValueError(f"Unsupported attention source: {source}")


def get_wsi_name(data):
    if hasattr(data, "wsi_dir"):
        wsi_dir = data.wsi_dir
        if isinstance(wsi_dir, (list, tuple)):
            wsi_dir = wsi_dir[0]
        return os.path.basename(str(wsi_dir))
    return "unknown_wsi"


def clone_graph_with_subset(data, keep_indices):
    keep_indices = torch.as_tensor(sorted(set(int(i) for i in keep_indices)), dtype=torch.long)
    if keep_indices.numel() == 0:
        raise ValueError("keep_indices must contain at least one node.")

    num_nodes = data.x.size(0)
    mapping = torch.full((num_nodes,), -1, dtype=torch.long)
    mapping[keep_indices] = torch.arange(keep_indices.numel(), dtype=torch.long)

    edge_index = data.edge_index.cpu()
    edge_mask = (mapping[edge_index[0]] >= 0) & (mapping[edge_index[1]] >= 0)
    new_edge_index = mapping[edge_index[:, edge_mask]]

    new_data = Data(
        x=data.x.cpu()[keep_indices].clone(),
        edge_index=new_edge_index.clone(),
        pos=data.pos.cpu()[keep_indices].clone(),
        label=data.label.cpu().clone(),
        batch=torch.zeros(keep_indices.numel(), dtype=torch.long),
    )

    if hasattr(data, "raw_pos") and data.raw_pos is not None:
        new_data.raw_pos = data.raw_pos.cpu()[keep_indices].clone()
    if hasattr(data, "aux_label"):
        new_data.aux_label = data.aux_label.cpu().clone()
    if hasattr(data, "wsi_dir"):
        new_data.wsi_dir = data.wsi_dir
    return new_data


def get_keep_indices(scores, ratio, strategy, rng):
    n = len(scores)
    remove_k = min(n - 1, int(round(n * ratio)))
    if remove_k <= 0:
        return np.arange(n)

    if strategy == "topk":
        remove_idx = np.argsort(scores)[-remove_k:]
    elif strategy == "bottomk":
        remove_idx = np.argsort(scores)[:remove_k]
    elif strategy == "random":
        remove_idx = rng.choice(n, size=remove_k, replace=False)
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    keep_mask = np.ones(n, dtype=bool)
    keep_mask[remove_idx] = False
    return np.where(keep_mask)[0]


def compute_auc(df_group):
    ordered = df_group.sort_values("ratio")
    x = ordered["ratio"].to_numpy()
    y = ordered["prob_norm"].to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return np.nan
    return float(np.trapz(y[valid], x[valid]))


def plot_curves(curve_df, output_dir):
    for branch in sorted(curve_df["branch"].unique()):
        branch_df = curve_df[curve_df["branch"] == branch]
        for source in ATTENTION_SOURCES:
            source_df = branch_df[branch_df["attention_source"] == source]
            if source_df.empty:
                continue
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for strategy in STRATEGIES:
                strat_df = source_df[source_df["strategy"] == strategy]
                if strat_df.empty:
                    continue
                grouped = strat_df.groupby("ratio", as_index=False)["prob_norm"].agg(["mean", "std"]).reset_index()
                ax.plot(grouped["ratio"], grouped["mean"], marker="o", label=strategy)
                std = grouped["std"].fillna(0.0)
                ax.fill_between(
                    grouped["ratio"],
                    grouped["mean"] - std,
                    grouped["mean"] + std,
                    alpha=0.15,
                )
            ax.set_xlabel("Deletion ratio")
            ax.set_ylabel("Normalized target probability")
            ax.set_ylim(bottom=0.0)
            ax.set_title(f"Deletion curve - {branch} / {source}")
            ax.legend()
            plt.tight_layout()
            plt.savefig(
                os.path.join(output_dir, f"deletion_curve_{branch}_{source}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)


def main():
    args = Config()
    if not args.RESUME:
        raise ValueError("Config.RESUME must point to a trained checkpoint.")
    checkpoint_path = resolve_project_path(args.RESUME)
    if checkpoint_path is None:
        raise ValueError("Failed to resolve Config.RESUME to a checkpoint path.")
    args.RESUME = str(checkpoint_path)
    output_dir = str(
        resolve_artifact_dir(
            "explain_perturbation",
            config=args,
            checkpoint_path=checkpoint_path,
            run_dir=resolve_run_dir(config=args, checkpoint_path=checkpoint_path),
            fallback=OUTPUT_DIR,
        )
    )

    device = args.DEVICE
    rng = np.random.default_rng(SEED)
    os.makedirs(output_dir, exist_ok=True)

    model = build_model(args, device)
    loader_mag1, loader_mag6 = build_loaders(args, device)

    rows = []
    if args.MODEL_TYPE == "dual":
        iterator = zip(loader_mag1, loader_mag6)
    else:
        iterator = ((data, None) for data in loader_mag1)

    for sample_idx, (data_mag1, data_mag6) in enumerate(iterator):
        outputs = run_forward(
            model,
            args.MODEL_TYPE,
            device,
            data_mag1,
            data_mag6,
            return_attention=True,
        )
        logits = outputs[0]
        attn_info = outputs[4]
        probs = torch.softmax(logits, dim=1).detach().cpu()
        pred_class = int(torch.argmax(probs[0]).item())
        base_prob = float(probs[0, pred_class].item())
        true_label = int(data_mag1.label.view(-1)[0].item()) if hasattr(data_mag1, "label") else -1
        wsi_name = get_wsi_name(data_mag1)

        branches = [("mag1", data_mag1)]
        if args.MODEL_TYPE == "dual" and is_valid_graph(data_mag6) and "mag6" in attn_info:
            branches.append(("mag6", data_mag6))

        for branch_name, branch_data in branches:
            for source in ATTENTION_SOURCES:
                scores = extract_attention(attn_info, args.MODEL_TYPE, branch_name, source)
                num_nodes = len(scores)
                if num_nodes < 2:
                    continue

                for strategy in STRATEGIES:
                    repeats = RANDOM_REPEATS if strategy == "random" else 1
                    for repeat in range(repeats):
                        for ratio in DELETION_RATIOS:
                            keep_idx = get_keep_indices(scores, ratio, strategy, rng)
                            perturbed_branch = clone_graph_with_subset(branch_data, keep_idx)

                            if args.MODEL_TYPE == "dual":
                                if branch_name == "mag1":
                                    out = run_forward(model, args.MODEL_TYPE, device, perturbed_branch, data_mag6)
                                else:
                                    out = run_forward(model, args.MODEL_TYPE, device, data_mag1, perturbed_branch)
                            else:
                                out = run_forward(model, args.MODEL_TYPE, device, perturbed_branch)

                            pert_probs = torch.softmax(out[0], dim=1).detach().cpu()
                            target_prob = float(pert_probs[0, pred_class].item())
                            rows.append({
                                "sample_idx": sample_idx,
                                "wsi_id": wsi_name,
                                "true_label": true_label,
                                "pred_class": pred_class,
                                "branch": branch_name,
                                "attention_source": source,
                                "strategy": strategy,
                                "repeat": repeat,
                                "ratio": ratio,
                                "num_nodes": num_nodes,
                                "kept_nodes": int(len(keep_idx)),
                                "base_prob": base_prob,
                                "target_prob": target_prob,
                                "prob_drop": base_prob - target_prob,
                                "prob_norm": target_prob / max(base_prob, 1e-8),
                            })

    result_df = pd.DataFrame(rows)
    result_path = os.path.join(output_dir, "deletion_results.csv")
    result_df.to_csv(result_path, index=False)

    auc_rows = []
    group_cols = ["sample_idx", "wsi_id", "branch", "attention_source", "strategy", "repeat"]
    for keys, group in result_df.groupby(group_cols):
        auc_rows.append({
            "sample_idx": keys[0],
            "wsi_id": keys[1],
            "branch": keys[2],
            "attention_source": keys[3],
            "strategy": keys[4],
            "repeat": keys[5],
            "auc_prob_norm": compute_auc(group),
        })
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(os.path.join(output_dir, "deletion_auc.csv"), index=False)

    summary_df = auc_df.groupby(
        ["branch", "attention_source", "strategy"],
        as_index=False,
    ).agg(
        auc_mean=("auc_prob_norm", "mean"),
        auc_std=("auc_prob_norm", "std"),
        auc_min=("auc_prob_norm", "min"),
        auc_max=("auc_prob_norm", "max"),
    )
    summary_df.to_csv(os.path.join(output_dir, "deletion_auc_summary.csv"), index=False)

    plot_curves(result_df, output_dir)

    print(f"Saved raw results to {result_path}", flush=True)
    print(f"Saved AUC summary to {os.path.join(output_dir, 'deletion_auc_summary.csv')}", flush=True)


if __name__ == "__main__":
    main()


