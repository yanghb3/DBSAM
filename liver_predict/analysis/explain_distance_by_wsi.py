import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from liver_predict.config import Config
from liver_predict.utils.run_utils import resolve_artifact_dir, resolve_eval_dir, resolve_project_path, resolve_run_dir

INPUT_FILE = os.path.join("result_visualization", "val_attention_scores.csv")
OUTPUT_DIR = "explain_distance_by_wsi"
SAMPLE_SIZE = 200000
REG_SAMPLE_SIZE = 2000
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


def sample_distance_diff(weights, coords, sample_size=SAMPLE_SIZE, seed=SEED):
    n = len(weights)
    if n < 2:
        return pd.DataFrame(columns=["distance", "weight_diff"])

    max_pairs = n * (n - 1)
    sample_size = min(sample_size, max_pairs)
    if sample_size <= 0:
        return pd.DataFrame(columns=["distance", "weight_diff"])

    rng = np.random.default_rng(seed)
    indices_i = rng.integers(0, n, size=sample_size)
    indices_j = rng.integers(0, n, size=sample_size)

    mask = indices_i != indices_j
    indices_i = indices_i[mask]
    indices_j = indices_j[mask]

    coords_i = coords[indices_i]
    coords_j = coords[indices_j]
    distances = np.sqrt(np.sum((coords_i - coords_j) ** 2, axis=1))

    weights_i = weights[indices_i]
    weights_j = weights[indices_j]
    weight_diffs = np.abs(weights_i - weights_j)

    return pd.DataFrame({
        "distance": distances,
        "weight_diff": weight_diffs,
    })


def plot_wsi_trend(wsi_id, gnn_corr, trans_corr, output_dir):
    if gnn_corr.empty or trans_corr.empty:
        return

    gnn_sample = gnn_corr.sample(min(REG_SAMPLE_SIZE, len(gnn_corr)))
    trans_sample = trans_corr.sample(min(REG_SAMPLE_SIZE, len(trans_corr)))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.regplot(
        x="distance",
        y="weight_diff",
        data=gnn_sample,
        scatter_kws={"alpha": 0.3},
    )
    plt.title("GAT: weight difference vs distance")

    plt.subplot(1, 2, 2)
    sns.regplot(
        x="distance",
        y="weight_diff",
        data=trans_sample,
        scatter_kws={"alpha": 0.3},
    )
    plt.title("Transformer: weight difference vs distance")

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"distance_trend_{wsi_id}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    global OUTPUT_DIR

    cfg = Config()
    checkpoint_path = resolve_project_path(getattr(cfg, "RESUME", ""))
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    if run_dir is not None:
        input_file = os.path.join(resolve_eval_dir(config=cfg, checkpoint_path=checkpoint_path, run_dir=run_dir), "val_attention_scores.csv")
        OUTPUT_DIR = str(
            resolve_artifact_dir(
                "explain_distance_by_wsi",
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

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    wsi_ids = df["wsi_id"].unique()

    for wsi_id in wsi_ids:
        wsi_data = df[df["wsi_id"] == wsi_id]
        coords = wsi_data[["x", "y"]].values
        gnn_weights = wsi_data["gnn_avg"].values
        trans_weights = wsi_data["trans_avg"].values

        gnn_corr = sample_distance_diff(gnn_weights, coords)
        trans_corr = sample_distance_diff(trans_weights, coords)
        plot_wsi_trend(wsi_id, gnn_corr, trans_corr, OUTPUT_DIR)

    print(f"Saved {len(wsi_ids)} plots to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()


