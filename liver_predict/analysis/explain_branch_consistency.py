import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

from liver_predict.config import Config
from liver_predict.utils.run_utils import resolve_artifact_dir, resolve_eval_dir, resolve_project_path, resolve_run_dir

INPUT_FILE = os.path.join("result_visualization", "val_attention_scores.csv")
OUTPUT_DIR = "explain_branch_consistency"
TOPK_RATIO = 0.1

GNN_HEAD_COLS = [
    "gnn_weight_head1",
    "gnn_weight_head2",
    "gnn_weight_head3",
    "gnn_weight_head4",
]
TRANS_HEAD_COLS = [
    "trans_weight_head1",
    "trans_weight_head2",
    "trans_weight_head3",
    "trans_weight_head4",
]


def add_avg_weights(df):
    if set(GNN_HEAD_COLS).issubset(df.columns):
        df["gnn_avg"] = df[GNN_HEAD_COLS].mean(axis=1)
    elif "gnn_attn" in df.columns:
        df["gnn_avg"] = df["gnn_attn"]
    elif "gnn_weight" in df.columns:
        df["gnn_avg"] = df["gnn_weight"]
    else:
        raise ValueError("Missing GNN weight columns.")

    if set(TRANS_HEAD_COLS).issubset(df.columns):
        df["trans_avg"] = df[TRANS_HEAD_COLS].mean(axis=1)
    elif "trans_attn" in df.columns:
        df["trans_avg"] = df["trans_attn"]
    elif "transformer_weight" in df.columns:
        df["trans_avg"] = df["transformer_weight"]
    else:
        raise ValueError("Missing Transformer weight columns.")

    return df


def ensure_wsi_id(df):
    if "wsi_id" in df.columns:
        return df
    if "wsi_dir" in df.columns:
        df["wsi_id"] = df["wsi_dir"].apply(lambda p: os.path.basename(str(p)))
        return df
    raise ValueError("Missing wsi_id or wsi_dir column.")


def normalize_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.clip(weights, 0, None)
    total = weights.sum()
    if total <= 0:
        return np.full(len(weights), 1.0 / max(len(weights), 1), dtype=np.float64)
    return weights / total


def weighted_center(coords, weights):
    weights = normalize_weights(weights)
    return np.sum(coords * weights[:, None], axis=0)


def topk_index_set(weights, ratio):
    n = len(weights)
    if n == 0:
        return set()
    k = max(1, int(np.ceil(n * ratio)))
    idx = np.argsort(weights)[-k:]
    return set(idx.tolist())


def jaccard(a, b):
    union = a | b
    if not union:
        return np.nan
    return len(a & b) / len(union)


def overlap_coefficient(a, b):
    denom = min(len(a), len(b))
    if denom == 0:
        return np.nan
    return len(a & b) / denom


def bbox_diagonal(coords):
    if len(coords) == 0:
        return np.nan
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return float(np.linalg.norm(maxs - mins))


def safe_corr(func, x, y):
    if len(x) < 2:
        return np.nan
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    try:
        return func(x, y)[0]
    except Exception:
        return np.nan


def compute_metrics(wsi_df, topk_ratio):
    coords = wsi_df[["x", "y"]].values.astype(np.float64)
    gnn = wsi_df["gnn_avg"].values.astype(np.float64)
    trans = wsi_df["trans_avg"].values.astype(np.float64)

    gnn_topk = topk_index_set(gnn, topk_ratio)
    trans_topk = topk_index_set(trans, topk_ratio)

    gnn_center = weighted_center(coords, gnn)
    trans_center = weighted_center(coords, trans)
    center_dist = float(np.linalg.norm(gnn_center - trans_center))
    diag = bbox_diagonal(coords)

    return {
        "n_points": len(wsi_df),
        "topk_jaccard": jaccard(gnn_topk, trans_topk),
        "topk_overlap_coef": overlap_coefficient(gnn_topk, trans_topk),
        "pearson_corr": safe_corr(pearsonr, gnn, trans),
        "spearman_corr": safe_corr(spearmanr, gnn, trans),
        "center_distance": center_dist,
        "center_distance_norm": center_dist / diag if diag and not np.isnan(diag) and diag > 0 else np.nan,
        "gnn_center_x": gnn_center[0],
        "gnn_center_y": gnn_center[1],
        "trans_center_x": trans_center[0],
        "trans_center_y": trans_center[1],
    }


def plot_metric_hist(df, metric, output_dir):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.histplot(df[metric].dropna(), kde=True, ax=ax, color="#377eb8")
    ax.set_title(metric)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{metric}_hist.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metric_box(df, metrics, output_dir):
    melted = df[metrics].melt(var_name="metric", value_name="value")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=melted, x="metric", y="value", ax=ax, palette="Set2")
    ax.set_title("Branch Consistency Metrics")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_consistency_boxplot.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_center_shift(df, output_dir):
    valid = df.dropna(subset=["gnn_center_x", "gnn_center_y", "trans_center_x", "trans_center_y"])
    if valid.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(valid["gnn_center_x"], valid["gnn_center_y"], s=18, alpha=0.7, label="GAT center")
    ax.scatter(valid["trans_center_x"], valid["trans_center_y"], s=18, alpha=0.7, label="Transformer center")
    for _, row in valid.iterrows():
        ax.plot(
            [row["gnn_center_x"], row["trans_center_x"]],
            [row["gnn_center_y"], row["trans_center_y"]],
            color="gray",
            alpha=0.15,
            linewidth=0.8,
        )
    ax.set_title("Attention Center Shift")
    ax.legend()
    ax.axis("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "attention_center_shift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_group(df, tag, topk_ratio):
    output_dir = os.path.join(OUTPUT_DIR, tag)
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for wsi_id, wsi_df in df.groupby("wsi_id"):
        metrics = compute_metrics(wsi_df, topk_ratio)
        metrics["wsi_id"] = wsi_id
        rows.append(metrics)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(output_dir, "branch_consistency_metrics.csv"), index=False)

    summary = metrics_df.describe().transpose()
    summary.to_csv(os.path.join(output_dir, "branch_consistency_summary.csv"))

    metrics = [
        "topk_jaccard",
        "topk_overlap_coef",
        "pearson_corr",
        "spearman_corr",
        "center_distance",
        "center_distance_norm",
    ]
    for metric in metrics:
        plot_metric_hist(metrics_df, metric, output_dir)
    plot_metric_box(metrics_df, metrics, output_dir)
    plot_center_shift(metrics_df, output_dir)

    print(f"[{tag}] saved {len(metrics_df)} WSI metrics to {output_dir}", flush=True)
    print(summary[["mean", "std", "min", "max"]], flush=True)


def main():
    global OUTPUT_DIR

    cfg = Config()
    checkpoint_path = resolve_project_path(getattr(cfg, "RESUME", ""))
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    if run_dir is not None:
        input_file = os.path.join(resolve_eval_dir(config=cfg, checkpoint_path=checkpoint_path, run_dir=run_dir), "val_attention_scores.csv")
        output_root = str(
            resolve_artifact_dir(
                "explain_branch_consistency",
                config=cfg,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                fallback=OUTPUT_DIR,
            )
        )
    else:
        input_file = str(resolve_project_path(INPUT_FILE))
        output_root = str(resolve_project_path(OUTPUT_DIR))
    OUTPUT_DIR = output_root

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Missing input file: {input_file}")

    df = pd.read_csv(input_file)
    df = add_avg_weights(df)
    df = ensure_wsi_id(df)

    if "mag" in df.columns:
        for mag in sorted(df["mag"].unique()):
            analyze_group(df[df["mag"] == mag].copy(), f"mag_{mag}", TOPK_RATIO)
    else:
        analyze_group(df, "all", TOPK_RATIO)


if __name__ == "__main__":
    main()


