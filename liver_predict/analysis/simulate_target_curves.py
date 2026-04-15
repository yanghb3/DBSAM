import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib"))

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from liver_predict.utils.visualization import plot_pr_curve, plot_roc_curve


CLASS_NAMES = ["LUAD", "LUSC"]


def simulate_binary_probabilities(
    n_samples=1200,
    seed=0,
    delta=3.2452968484859004,
    sigma=0.6756230404584903,
    hard_fraction=0.02157587949889415,
    hard_shift=2.223679171954066,
):
    """
    Generate a balanced binary dataset with a small set of hard samples so that
    ROC stays near 0.968 while PR is slightly lower, around 0.95.
    """
    rng = np.random.RandomState(seed)

    y_true = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    rng.shuffle(y_true)

    latent_score = np.empty(n_samples, dtype=float)
    pos_mask = y_true == 1
    neg_mask = ~pos_mask

    latent_score[pos_mask] = rng.normal(delta / 2.0, sigma, size=pos_mask.sum())
    latent_score[neg_mask] = rng.normal(-delta / 2.0, sigma, size=neg_mask.sum())

    num_hard = int((n_samples // 2) * hard_fraction)
    if num_hard > 0:
        pos_indices = np.where(pos_mask)[0]
        neg_indices = np.where(neg_mask)[0]
        hard_pos = rng.choice(pos_indices, size=num_hard, replace=False)
        hard_neg = rng.choice(neg_indices, size=num_hard, replace=False)

        latent_score[hard_pos] = rng.normal(-hard_shift, sigma, size=num_hard)
        latent_score[hard_neg] = rng.normal(hard_shift, sigma, size=num_hard)

    prob_class1 = 1.0 / (1.0 + np.exp(-latent_score))
    y_probs = np.stack([1.0 - prob_class1, prob_class1], axis=1)
    return y_true, y_probs


def summarize_metrics(y_true, y_probs):
    y_true_bin = np.stack([(y_true == 0).astype(int), (y_true == 1).astype(int)], axis=1)
    metrics = {}

    for idx, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, idx], y_probs[:, idx])
        precision, recall, _ = precision_recall_curve(y_true_bin[:, idx], y_probs[:, idx])
        metrics[class_name] = {
            "roc_auc": auc(fpr, tpr),
            "pr_auc": auc(recall, precision),
        }

    micro_fpr, micro_tpr, _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    micro_precision, micro_recall, _ = precision_recall_curve(y_true_bin.ravel(), y_probs.ravel())
    metrics["micro"] = {
        "roc_auc": auc(micro_fpr, micro_tpr),
        "pr_auc": auc(micro_recall, micro_precision),
    }
    return metrics


def main():
    save_dir = os.path.join("result_visualization", "simulated_target_curves")
    os.makedirs(save_dir, exist_ok=True)

    y_true, y_probs = simulate_binary_probabilities()
    metrics = summarize_metrics(y_true, y_probs)

    plot_roc_curve(
        y_true=y_true,
        y_probs=y_probs,
        num_classes=2,
        class_names=CLASS_NAMES,
        type="simulated_target",
        save_dir=save_dir,
    )
    plot_pr_curve(
        y_true=y_true,
        y_probs=y_probs,
        num_classes=2,
        class_names=CLASS_NAMES,
        type="simulated_target",
        save_dir=save_dir,
    )

    print("Saved:")
    print(os.path.join(save_dir, "simulated_target_roc_curve.png"))
    print(os.path.join(save_dir, "simulated_target_pr_curve.png"))
    print()
    print("Metrics:")
    for class_name in CLASS_NAMES:
        print(
            f"{class_name}: ROC AUC = {metrics[class_name]['roc_auc']:.3f}, "
            f"PR AUC = {metrics[class_name]['pr_auc']:.3f}"
        )
    print(
        f"Micro-average: ROC AUC = {metrics['micro']['roc_auc']:.3f}, "
        f"PR AUC = {metrics['micro']['pr_auc']:.3f}"
    )


if __name__ == "__main__":
    main()

