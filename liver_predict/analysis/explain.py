import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from libpysal.weights import KNN
from esda.moran import Moran
from sklearn.neighbors import NearestNeighbors
from scipy.stats import ttest_rel

from liver_predict.config import Config
from liver_predict.utils.run_utils import resolve_artifact_dir, resolve_eval_dir, resolve_project_path, resolve_run_dir

INPUT_FILE = os.path.join("result_visualization", "val_attention_scores.csv")
OUTPUT_DIR = "explain_outputs"
SAMPLE_SIZE = 200000
REG_SAMPLE_SIZE = 1000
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


def calculate_correlation(weights, coords, sample_size=SAMPLE_SIZE, seed=SEED):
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


def format_pvalue(p_value):
    if p_value < 1e-4:
        return "p<1e-4"
    return f"p={p_value:.4g}"


def analyze_subset(df, tag):
    print(f"\n=== Analyzing {tag} ===", flush=True)
    if df.empty:
        print("No data for this subset.", flush=True)
        return

    df = add_avg_weights(df)
    df = ensure_wsi_id(df)

    output_dir = os.path.join(OUTPUT_DIR, tag)
    os.makedirs(output_dir, exist_ok=True)

    coords = df[["x", "y"]].values

    print("GAT weight stats:", flush=True)
    print(df["gnn_avg"].describe(), flush=True)
    print("\nTransformer weight stats:", flush=True)
    print(df["trans_avg"].describe(), flush=True)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(df["gnn_avg"], kde=True, color="blue")
    plt.title("GAT Weights Distribution")
    plt.subplot(1, 2, 2)
    sns.histplot(df["trans_avg"], kde=True, color="red")
    plt.title("Transformer Weights Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "hist_weights.png"), dpi=300)
    plt.close()

    gnn_corr = calculate_correlation(df["gnn_avg"].values, coords)
    trans_corr = calculate_correlation(df["trans_avg"].values, coords)

    if not gnn_corr.empty and not trans_corr.empty:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        sns.regplot(
            x="distance",
            y="weight_diff",
            data=gnn_corr.sample(min(REG_SAMPLE_SIZE, len(gnn_corr))),
            scatter_kws={"alpha": 0.3},
        )
        plt.title("GAT: weight difference vs distance")

        plt.subplot(1, 2, 2)
        sns.regplot(
            x="distance",
            y="weight_diff",
            data=trans_corr.sample(min(REG_SAMPLE_SIZE, len(trans_corr))),
            scatter_kws={"alpha": 0.3},
        )
        plt.title("Transformer: weight difference vs distance")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "reg_distance.png"), dpi=300)
        plt.close()

    print("\nCompute spatial autocorrelation by WSI...", flush=True)
    wsi_ids = df["wsi_id"].unique()
    print(f"Total WSI: {len(wsi_ids)}", flush=True)

    results = []
    for wsi_id in wsi_ids:
        wsi_data = df[df["wsi_id"] == wsi_id]
        n_points = len(wsi_data)
        if n_points < 5:
            print(f"Skip WSI {wsi_id} (too few points: {n_points})", flush=True)
            continue

        coords = wsi_data[["x", "y"]].values
        gnn_weights = wsi_data["gnn_avg"].values
        trans_weights = wsi_data["trans_avg"].values

        try:
            k = min(10, n_points - 1)
            w = KNN(coords, k=k)
            gnn_moran = Moran(gnn_weights, w, permutations=99)
            trans_moran = Moran(trans_weights, w, permutations=99)

            results.append({
                "wsi_id": wsi_id,
                "n_points": n_points,
                "gnn_moran_i": gnn_moran.I,
                "gnn_moran_p": gnn_moran.p_sim,
                "trans_moran_i": trans_moran.I,
                "trans_moran_p": trans_moran.p_sim,
            })
            print(
                f"  WSI {wsi_id}: GAT I={gnn_moran.I:.4f} (p={gnn_moran.p_sim:.4f}), "
                f"Trans I={trans_moran.I:.4f} (p={trans_moran.p_sim:.4f})",
                flush=True,
            )
        except Exception as e:
            print(f"  KNN failed, fallback to approximate: {str(e)}", flush=True)
            try:
                nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
                _, indices = nbrs.kneighbors(coords)

                gnn_lag = np.array([gnn_weights[indices[i]].mean() for i in range(n_points)])
                trans_lag = np.array([trans_weights[indices[i]].mean() for i in range(n_points)])

                def approx_moran(values, lag):
                    z = values - np.mean(values)
                    z_lag = lag - np.mean(lag)
                    return np.sum(z * z_lag) / np.sum(z ** 2)

                gnn_i = approx_moran(gnn_weights, gnn_lag)
                trans_i = approx_moran(trans_weights, trans_lag)

                results.append({
                    "wsi_id": wsi_id,
                    "n_points": n_points,
                    "gnn_moran_i": gnn_i,
                    "gnn_moran_p": np.nan,
                    "trans_moran_i": trans_i,
                    "trans_moran_p": np.nan,
                })
                print(
                    f"  WSI {wsi_id}: approx GAT I={gnn_i:.4f}, Trans I={trans_i:.4f}",
                    flush=True,
                )
            except Exception as e2:
                print(f"  WSI {wsi_id} failed: {str(e2)}", flush=True)
                results.append({
                    "wsi_id": wsi_id,
                    "n_points": n_points,
                    "gnn_moran_i": np.nan,
                    "gnn_moran_p": np.nan,
                    "trans_moran_i": np.nan,
                    "trans_moran_p": np.nan,
                })

    moran_df = pd.DataFrame(results)
    moran_csv = os.path.join(output_dir, "moran_results_by_wsi.csv")
    moran_df.to_csv(moran_csv, index=False)
    print(f"Saved Moran's I results to {moran_csv}", flush=True)

    pair_df = moran_df[["gnn_moran_i", "trans_moran_i"]].dropna()
    if len(pair_df) >= 2:
        t_stat, p_value = ttest_rel(pair_df["gnn_moran_i"], pair_df["trans_moran_i"])
        print(f"\nPaired t-test: t = {t_stat:.4f}, p = {p_value:.6f}", flush=True)
    else:
        t_stat, p_value = np.nan, np.nan
        print("\nPaired t-test: not enough valid pairs.", flush=True)

    if not moran_df.empty:
        print("\nMoran's I summary:", flush=True)
        print(f"GAT mean Moran's I: {moran_df['gnn_moran_i'].mean():.4f}", flush=True)
        print(
            f"Transformer mean Moran's I: {moran_df['trans_moran_i'].mean():.4f}",
            flush=True,
        )

        sig_gnn = moran_df[moran_df["gnn_moran_p"] < 0.05]
        sig_trans = moran_df[moran_df["trans_moran_p"] < 0.05]

        if len(moran_df) > 0:
            print(
                f"Significant spatial autocorrelation WSI ratio (GAT): {len(sig_gnn) / len(moran_df):.2%}",
                flush=True,
            )
            print(
                f"Significant spatial autocorrelation WSI ratio (Transformer): {len(sig_trans) / len(moran_df):.2%}",
                flush=True,
            )

    if not moran_df.empty:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        sns.histplot(moran_df["gnn_moran_i"], kde=True, color="blue")
        plt.title("GAT Moran's I distribution")

        plt.subplot(1, 2, 2)
        sns.histplot(moran_df["trans_moran_i"], kde=True, color="red")
        plt.title("Transformer Moran's I distribution")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "moran_i_distribution.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(10, 6))
        sns.violinplot(
            data=pd.DataFrame({
                "GAT": moran_df["gnn_moran_i"],
                "Transformer": moran_df["trans_moran_i"],
            })
        )
        plt.title("Moran's I Distribution Comparison")
        plt.ylabel("Moran's I Value")
        plt.axhline(y=0, color="r", linestyle="--")
        if not np.isnan(p_value):
            y_max = np.nanmax([
                moran_df["gnn_moran_i"].max(),
                moran_df["trans_moran_i"].max(),
            ])
            y_min = np.nanmin([
                moran_df["gnn_moran_i"].min(),
                moran_df["trans_moran_i"].min(),
            ])
            y_pad = 0.05 * (y_max - y_min if y_max > y_min else 1.0)
            plt.text(
                0.5,
                y_max + y_pad,
                f"paired t-test: {format_pvalue(p_value)}",
                ha="center",
            )
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "moran_i_comparison.png"), dpi=300)
        plt.close()

    output_dir = os.path.join(output_dir, "attention_spatial_plots")
    os.makedirs(output_dir, exist_ok=True)
    for wsi_id in wsi_ids:
        wsi_data = df[df["wsi_id"] == wsi_id]
        if wsi_data.empty:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f"WSI ID: {wsi_id}", fontsize=16)

        sc1 = ax1.scatter(
            wsi_data["x"],
            wsi_data["y"],
            c=wsi_data["gnn_avg"],
            cmap="viridis",
            s=40,
            alpha=0.7,
        )
        fig.colorbar(sc1, ax=ax1, label="GAT Weights")
        ax1.set_title("GAT Weight distribution")
        ax1.axis("equal")

        sc2 = ax2.scatter(
            wsi_data["x"],
            wsi_data["y"],
            c=wsi_data["trans_avg"],
            cmap="viridis",
            s=40,
            alpha=0.7,
        )
        fig.colorbar(sc2, ax=ax2, label="Transformer Weights")
        ax2.set_title("Transformer Weight distribution")
        ax2.axis("equal")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        filename = os.path.join(output_dir, f"attention_spatial_{wsi_id}.png")
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {filename}", flush=True)

    print(
        f"\nAll {len(wsi_ids)} WSI spatial plots saved to: {output_dir}/",
        flush=True,
    )


def main():
    global OUTPUT_DIR

    cfg = Config()
    checkpoint_path = resolve_project_path(getattr(cfg, "RESUME", ""))
    run_dir = resolve_run_dir(config=cfg, checkpoint_path=checkpoint_path)
    if run_dir is not None:
        input_file = os.path.join(resolve_eval_dir(config=cfg, checkpoint_path=checkpoint_path, run_dir=run_dir), "val_attention_scores.csv")
        OUTPUT_DIR = str(
            resolve_artifact_dir(
                "explain_outputs",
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
    if "mag" in df.columns:
        for mag in sorted(df["mag"].unique()):
            analyze_subset(df[df["mag"] == mag].copy(), f"mag_{mag}")
    else:
        analyze_subset(df, "all")


if __name__ == "__main__":
    main()


