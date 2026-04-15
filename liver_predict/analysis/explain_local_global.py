import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress, ttest_rel

from liver_predict.config import Config
from liver_predict.utils.run_utils import resolve_artifact_dir, resolve_eval_dir, resolve_project_path, resolve_run_dir

try:
    from scipy.spatial import ConvexHull
except Exception:
    ConvexHull = None

try:
    from libpysal.weights import KNN
    from esda.moran import Moran
except Exception:
    KNN = None
    Moran = None

INPUT_FILE = os.path.join("result_visualization", "val_attention_scores.csv")
OUTPUT_DIR = "explain_local_global"

TOPK_RATIO = 0.1
PAIR_SAMPLE_SIZE = 200000
SEED = 42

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
        return np.full_like(weights, 1.0 / len(weights))
    return weights / total


def weighted_radius(coords, weights):
    weights = normalize_weights(weights)
    centroid = np.sum(coords * weights[:, None], axis=0)
    dist_sq = np.sum((coords - centroid) ** 2, axis=1)
    return np.sqrt(np.sum(weights * dist_sq))


def entropy_norm(weights):
    weights = normalize_weights(weights)
    eps = 1e-12
    ent = -np.sum(weights * np.log(weights + eps))
    return ent / np.log(len(weights) + eps)


def concentration_index(weights):
    weights = normalize_weights(weights)
    return 1.0 - np.sum(weights ** 2)


def topk_area_ratio(coords, weights, topk_ratio=TOPK_RATIO):
    if ConvexHull is None:
        return np.nan
    n = len(weights)
    if n < 3:
        return 0.0
    k = max(3, int(n * topk_ratio))
    topk_idx = np.argsort(weights)[-k:]
    topk_coords = coords[topk_idx]
    try:
        hull = ConvexHull(topk_coords)
        hull_area = hull.volume
    except Exception:
        return 0.0

    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)
    bbox_area = max(1e-8, (x_max - x_min) * (y_max - y_min))
    return hull_area / bbox_area


def sample_distance_stats(weights, coords, sample_size=PAIR_SAMPLE_SIZE, seed=SEED):
    n = len(weights)
    if n < 2:
        return np.nan, np.nan

    max_pairs = n * (n - 1)
    sample_size = min(sample_size, max_pairs)
    if sample_size <= 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    idx_i = rng.integers(0, n, size=sample_size)
    idx_j = rng.integers(0, n, size=sample_size)
    mask = idx_i != idx_j
    idx_i = idx_i[mask]
    idx_j = idx_j[mask]

    coords_i = coords[idx_i]
    coords_j = coords[idx_j]
    distances = np.sqrt(np.sum((coords_i - coords_j) ** 2, axis=1))
    weight_diff = np.abs(weights[idx_i] - weights[idx_j])

    if len(distances) < 2:
        return np.nan, np.nan
    if np.allclose(distances, distances[0]):
        return np.nan, np.nan

    lr = linregress(distances, weight_diff)
    return lr.slope, lr.rvalue


def moran_i(values, coords):
    if KNN is None or Moran is None:
        return np.nan
    n = len(values)
    if n < 5:
        return np.nan
    k = min(10, n - 1)
    try:
        w = KNN(coords, k=k)
        mi = Moran(values, w, permutations=99)
        return mi.I
    except Exception:
        return np.nan


def compute_metrics(wsi_data, topk_ratio):
    coords = wsi_data[["x", "y"]].values.astype(np.float64)
    gnn = wsi_data["gnn_avg"].values.astype(np.float64)
    trans = wsi_data["trans_avg"].values.astype(np.float64)

    metrics = {
        "gnn_radius": weighted_radius(coords, gnn),
        "trans_radius": weighted_radius(coords, trans),
        "gnn_entropy": entropy_norm(gnn),
        "trans_entropy": entropy_norm(trans),
        "gnn_concentration": concentration_index(gnn),
        "trans_concentration": concentration_index(trans),
        "gnn_topk_area_ratio": topk_area_ratio(coords, gnn, topk_ratio),
        "trans_topk_area_ratio": topk_area_ratio(coords, trans, topk_ratio),
    }

    gnn_slope, gnn_r = sample_distance_stats(gnn, coords)
    trans_slope, trans_r = sample_distance_stats(trans, coords)
    metrics["gnn_dist_slope"] = gnn_slope
    metrics["trans_dist_slope"] = trans_slope
    metrics["gnn_dist_r"] = gnn_r
    metrics["trans_dist_r"] = trans_r

    metrics["gnn_moran_i"] = moran_i(gnn, coords)
    metrics["trans_moran_i"] = moran_i(trans, coords)
    return metrics


def paired_test(df, col_gnn, col_trans):
    pair = df[[col_gnn, col_trans]].dropna()
    if len(pair) < 2:
        return np.nan, np.nan
    stat, pval = ttest_rel(pair[col_gnn], pair[col_trans])
    return stat, pval


def plot_metric_pair(df, metric, output_dir):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    x = df[f"gnn_{metric}"]
    y = df[f"trans_{metric}"]
    axes[0].scatter(x, y, alpha=0.7, s=20)
    axes[0].set_xlabel("GAT")
    axes[0].set_ylabel("Transformer")
    axes[0].set_title(f"{metric} scatter")
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.any():
        min_v = np.nanmin([x[valid].min(), y[valid].min()])
        max_v = np.nanmax([x[valid].max(), y[valid].max()])
        axes[0].plot([min_v, max_v], [min_v, max_v], "k--", linewidth=1)

    data = pd.DataFrame({
        "GAT": df[f"gnn_{metric}"],
        "Transformer": df[f"trans_{metric}"],
    }).melt(var_name="Model", value_name=metric)
    sns.violinplot(data=data, x="Model", y=metric, ax=axes[1], inner="box", palette="Set2")
    _, pval = paired_test(df, f"gnn_{metric}", f"trans_{metric}")
    axes[1].set_title(
        f"{metric} violin (p={pval:.3g})" if not np.isnan(pval) else f"{metric} violin (p=NA)"
    )

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{metric}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_group(df, tag, topk_ratio):
    if df.empty:
        return

    output_dir = os.path.join(OUTPUT_DIR, tag)
    os.makedirs(output_dir, exist_ok=True)

    wsi_ids = df["wsi_id"].unique()
    rows = []
    for wsi_id in wsi_ids:
        wsi_data = df[df["wsi_id"] == wsi_id]
        metrics = compute_metrics(wsi_data, topk_ratio)
        metrics["wsi_id"] = wsi_id
        metrics["n_points"] = len(wsi_data)
        rows.append(metrics)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(output_dir, "local_global_metrics.csv"), index=False)

    metrics = [
        "radius",
        "entropy",
        "concentration",
        "topk_area_ratio",
        "dist_slope",
        "moran_i",
    ]
    for metric in metrics:
        plot_metric_pair(metrics_df, metric, output_dir)

    summary = metrics_df.describe().transpose()
    summary.to_csv(os.path.join(output_dir, "metric_summary.csv"))
    print(f"[{tag}] saved {len(metrics_df)} WSI metrics to {output_dir}", flush=True)


def main():
    global OUTPUT_DIR

    cfg = Config()
    checkpoint_path = resolve_project_path(getattr(cfg, "RESUME", ""))
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    if run_dir is not None:
        input_file = os.path.join(resolve_eval_dir(config=cfg, checkpoint_path=checkpoint_path, run_dir=run_dir), "val_attention_scores.csv")
        OUTPUT_DIR = str(
            resolve_artifact_dir(
                "explain_local_global",
                config=cfg,
                checkpoint_path=checkpoint_path,
                run_dir=run_dir,
                fallback=OUTPUT_DIR,
            )
        )
    else:
        input_file = str(resolve_project_path(INPUT_FILE))
        OUTPUT_DIR = str(resolve_project_path(OUTPUT_DIR))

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


