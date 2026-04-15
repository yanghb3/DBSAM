import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.calibration import calibration_curve


RGB_CLASS_MARKERS = ['o', 'D', 's', 'P', 'X']
RGB_CLASS_SYMBOLS = ['circle', 'diamond', 'square', 'cross', 'x']
RGB_AXIS_TICKS = [0, 64, 128, 192, 255]


def _prepare_class_names(class_names, num_classes):
    if class_names is None:
        return [str(i) for i in range(num_classes)]
    class_names = list(class_names)
    if len(class_names) < num_classes:
        class_names = class_names + [str(i) for i in range(len(class_names), num_classes)]
    return class_names


def _prepare_binary_multiclass_targets(y_true, y_probs, num_classes):
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)

    if y_probs.ndim == 1:
        if num_classes != 2:
            raise ValueError("1D probabilities are only supported for binary classification.")
        y_probs = np.stack([1.0 - y_probs, y_probs], axis=1)

    if y_probs.ndim != 2:
        raise ValueError("y_probs must be a 2D array of shape [N, num_classes].")

    if y_probs.shape[1] != num_classes:
        raise ValueError(
            f"y_probs.shape[1] ({y_probs.shape[1]}) must equal num_classes ({num_classes})."
        )

    if num_classes == 2:
        y_true_bin = np.stack([(y_true == 0).astype(int), (y_true == 1).astype(int)], axis=1)
    else:
        y_true_bin = label_binarize(y_true, classes=np.arange(num_classes))
        if y_true_bin.ndim == 1:
            y_true_bin = y_true_bin[:, None]

    return y_true, y_probs, y_true_bin

def plot_roc_curve(y_true, y_probs, num_classes=4, class_names=['NAFLD', 'AIH', 'OS', 'PBC'], type='test',
                   save_dir='result_visualization'):
    """
    绘制多类ROC曲线（One-vs-Rest）
    Args:
        y_true: 真实标签 (list or np.array) [N, ]
        y_probs: 模型输出概率 (list or np.array) [N, num_classes]
        num_classes: 类别数
        class_names: 类别名称
        type: 保存文件类型标识
    """
    class_names = _prepare_class_names(class_names, num_classes)
    y_true, y_probs, y_true_bin = _prepare_binary_multiclass_targets(y_true, y_probs, num_classes)

    # 计算每个类别的ROC指标
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

        # 绘制单类ROC曲线
        plt.plot(fpr[i], tpr[i], lw=2,
                 label='{} (AUC = {:.3f})'.format(class_names[i], roc_auc[i]))

    # 微平均（Micro-average）
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    plt.plot(fpr["micro"], tpr["micro"],
             label='Micro-average (AUC = {:.3f})'.format(roc_auc["micro"]),
             color='deeppink', linestyle=':', linewidth=4)

    # 对角线
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{type}_roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

def print_confusion_matrix(y_true, y_pred, num_classes=4):
    """
    打印四分类模型的混淆矩阵

    参数:
    y_true (list/array): 真实标签
    y_pred (list/array): 预测标签
    """
    # 生成混淆矩阵，指定类别顺序为0-3
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # 格式化输出
    print("混淆矩阵 (行: 实际类别 | 列: 预测类别)")
    header = "\t".join([f"Pred {i}" for i in range(num_classes)])
    print(f"\t{header}")
    for i in range(num_classes):
        print(f"Actual {i}", end="\t")
        for j in range(num_classes):
            print(f"{cm[i, j]}", end="\t")
        print()

def plot_pr_curve(y_true, y_probs, num_classes=4, class_names=['NAFLD', 'AIH', 'OS', 'PBC'], type='test',
                  save_dir='result_visualization'):
    """
    ??????PR?????ne-vs-Rest??
    Args:
        y_true: ?????? (list or np.array) [N, ]
        y_probs: ????????? (list or np.array) [N, num_classes]
        num_classes: ?????
        class_names: ??????
        type: ????????????
    """
    class_names = _prepare_class_names(class_names, num_classes)
    y_true, y_probs, y_true_bin = _prepare_binary_multiclass_targets(y_true, y_probs, num_classes)

    # ???????????R???
    precision = dict()
    recall = dict()
    pr_auc = dict()

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        # ???PR???
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_probs[:, i])
        # ???AUC?????UC-ROC??????
        pr_auc[i] = auc(recall[i], precision[i])

        # ??????PR???
        plt.plot(recall[i], precision[i], lw=2,
                 label='{} (AUC = {:.3f})'.format(class_names[i], pr_auc[i]))

    # ??????Micro-average??
    precision["micro"], recall["micro"], _ = precision_recall_curve(
        y_true_bin.ravel(), y_probs.ravel())
    pr_auc["micro"] = auc(recall["micro"], precision["micro"])
    plt.plot(recall["micro"], precision["micro"],
             label='Micro-average (AUC = {:.3f})'.format(pr_auc["micro"]),
             color='deeppink', linestyle=':', linewidth=4)

    # ??????????????
    no_skill = np.sum(y_true_bin, axis=0) / len(y_true_bin)
    plt.plot([0, 1], [no_skill.mean(), no_skill.mean()], 'k--', lw=2,
             label='No Skill (AP={:.2f})'.format(no_skill.mean()))

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{type}_pr_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_calibration_curve(y_true, y_probs, num_classes=4, class_names=None, type='test',
                           n_bins=10, strategy='uniform', save_dir='result_visualization'):
    """
    Plot multi-class calibration curves (one-vs-rest).
    Args:
        y_true: true labels [N, ]
        y_probs: predicted probabilities [N, num_classes]
        num_classes: number of classes
        class_names: optional list of class names
        type: file name tag
        n_bins: number of bins
        strategy: 'uniform' or 'quantile'
        save_dir: output directory
    """
    class_names = _prepare_class_names(class_names, num_classes)
    y_true, y_probs, _ = _prepare_binary_multiclass_targets(y_true, y_probs, num_classes)

    plt.figure(figsize=(7.5, 6))
    for i in range(num_classes):
        y_true_bin = (y_true == i).astype(int)
        prob_true, prob_pred = calibration_curve(
            y_true_bin, y_probs[:, i], n_bins=n_bins, strategy=strategy
        )
        plt.plot(prob_pred, prob_true, marker='o', linewidth=1.8, label=class_names[i])

    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfectly calibrated')
    plt.xlabel('Predicted Probability')
    plt.ylabel('True Probability')
    plt.title('Calibration Curve')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{type}_calibration_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

def _map_embedding_to_rgb_axes(embedding):
    mins = embedding.min(axis=0)
    maxs = embedding.max(axis=0)
    spans = np.where(maxs > mins, maxs - mins, 1.0)
    return (embedding - mins) / spans * 255.0


def _get_class_marker_maps(unique_labels):
    marker_map = {}
    symbol_map = {}
    for idx, lab in enumerate(unique_labels):
        marker_map[lab] = RGB_CLASS_MARKERS[idx % len(RGB_CLASS_MARKERS)]
        symbol_map[lab] = RGB_CLASS_SYMBOLS[idx % len(RGB_CLASS_SYMBOLS)]
    return marker_map, symbol_map


def plot_dim_reduction(features, labels=None, method='pca', n_components=2,
                       class_names=None, type='test', save_dir='result_visualization',
                       random_state=42, palette=None, **kwargs):
    """
    Dimensionality reduction visualization.
    Args:
        features: [N, D] array-like or torch tensor
        labels: [N, ] optional labels for coloring
        method: 'pca', 'tsne', or 'umap'
        n_components: 2 or 3
        class_names: optional list of class names for legend
        type: file name tag
        save_dir: directory to save the figure
        random_state: random seed for reproducibility
        **kwargs: passed to the reducer
    """
    if n_components not in (2, 3):
        raise ValueError("n_components must be 2 or 3")

    if hasattr(features, "detach"):
        features = features.detach().cpu().numpy()
    features = np.asarray(features)
    labels = None if labels is None else np.asarray(labels)

    method = method.lower()
    if method == 'pca':
        reducer = PCA(n_components=n_components, random_state=random_state, **kwargs)
        embedding = reducer.fit_transform(features)
    elif method == 'tsne':
        reducer = TSNE(n_components=n_components, random_state=random_state, **kwargs)
        embedding = reducer.fit_transform(features)
    elif method == 'umap':
        try:
            from umap import UMAP
        except Exception as e:
            raise ImportError("UMAP is not installed. Please install umap-learn to use it.") from e
        reducer = UMAP(n_components=n_components, random_state=random_state, **kwargs)
        embedding = reducer.fit_transform(features)
    else:
        raise ValueError("method must be one of: 'pca', 'tsne', 'umap'")

    plot_embedding = _map_embedding_to_rgb_axes(embedding) if n_components == 3 else embedding
    plot_colors = plot_embedding / 255.0 if n_components == 3 else None

    os.makedirs(save_dir, exist_ok=True)
    if n_components == 3:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig, ax = plt.subplots(figsize=(8, 6))

    if labels is None:
        if n_components == 3:
            ax.scatter(
                plot_embedding[:, 0],
                plot_embedding[:, 1],
                plot_embedding[:, 2],
                s=16,
                alpha=0.85,
                c=plot_colors,
                marker=RGB_CLASS_MARKERS[0],
            )
        else:
            ax.scatter(embedding[:, 0], embedding[:, 1], s=12, alpha=0.8)
    else:
        unique_labels = np.unique(labels)
        if palette is None:
            palette = [
                "#e41a1c",
                "#377eb8",
                "#4daf4a",
                "#984ea3",
                "#ff7f00",
                "#ffff33",
                "#a65628",
                "#f781bf",
                "#999999",
            ]
        marker_map, _ = _get_class_marker_maps(unique_labels)
        if len(unique_labels) > len(palette):
            cmap = plt.cm.get_cmap('tab20', len(unique_labels))
            colors = [cmap(i) for i in range(len(unique_labels))]
        else:
            colors = palette
        legend_handles = []
        for idx, lab in enumerate(unique_labels):
            mask = labels == lab
            name = class_names[int(lab)] if class_names is not None and int(lab) < len(class_names) else str(lab)
            if n_components == 3:
                ax.scatter(
                    plot_embedding[mask, 0],
                    plot_embedding[mask, 1],
                    plot_embedding[mask, 2],
                    s=22,
                    alpha=0.9,
                    c=plot_colors[mask],
                    marker=marker_map[lab],
                )
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker=marker_map[lab],
                        color='w',
                        label=name,
                        markerfacecolor='dimgray',
                        markeredgecolor='dimgray',
                        markersize=7,
                        linestyle='None',
                    )
                )
            else:
                ax.scatter(embedding[mask, 0], embedding[mask, 1],
                           s=12, alpha=0.85, label=name, color=colors[idx])
        if n_components == 3:
            ax.legend(handles=legend_handles, loc='best', fontsize=9, title='Class')
        else:
            ax.legend(loc='best', fontsize=9)

    ax.set_title(f'{method.upper()} ({n_components}D)')
    if n_components == 3:
        ax.set_xlabel('R')
        ax.set_ylabel('G')
        ax.set_zlabel('B')
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        ax.set_xticks(RGB_AXIS_TICKS)
        ax.set_yticks(RGB_AXIS_TICKS)
        ax.set_zticks(RGB_AXIS_TICKS)
    else:
        ax.set_xlabel('Dim 1')
        ax.set_ylabel('Dim 2')
    plt.tight_layout()
    out_path = os.path.join(save_dir, f'{type}_{method}_{n_components}d.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    return embedding


def plot_dim_reduction_3d_interactive(features, labels=None, method='tsne',
                                      class_names=None, type='test',
                                      save_dir='result_visualization',
                                      random_state=42, palette=None, **kwargs):
    """
    Interactive 3D dimensionality reduction plot saved as HTML.
    Args:
        features: [N, D] array-like or torch tensor
        labels: [N, ] optional labels for coloring
        method: 'pca', 'tsne', or 'umap'
        class_names: optional list of class names for legend
        type: file name tag
        save_dir: directory to save the html
        random_state: random seed for reproducibility
        palette: list of hex colors
        **kwargs: passed to the reducer
    """
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        raise ImportError("plotly is required for interactive 3D plots.") from exc

    if hasattr(features, "detach"):
        features = features.detach().cpu().numpy()
    features = np.asarray(features)
    labels = None if labels is None else np.asarray(labels)

    method = method.lower()
    if method == 'pca':
        reducer = PCA(n_components=3, random_state=random_state, **kwargs)
        embedding = reducer.fit_transform(features)
    elif method == 'tsne':
        reducer = TSNE(n_components=3, random_state=random_state, **kwargs)
        embedding = reducer.fit_transform(features)
    elif method == 'umap':
        try:
            from umap import UMAP
        except Exception as exc:
            raise ImportError("UMAP is not installed. Please install umap-learn to use it.") from exc
        reducer = UMAP(n_components=3, random_state=random_state, **kwargs)
        embedding = reducer.fit_transform(features)
    else:
        raise ValueError("method must be one of: 'pca', 'tsne', 'umap'")

    plot_embedding = _map_embedding_to_rgb_axes(embedding)
    rgb_text = [
        f"rgb({int(round(r))},{int(round(g))},{int(round(b))})"
        for r, g, b in plot_embedding
    ]

    os.makedirs(save_dir, exist_ok=True)
    fig = go.Figure()
    if labels is None:
        fig.add_trace(
            go.Scatter3d(
                x=plot_embedding[:, 0],
                y=plot_embedding[:, 1],
                z=plot_embedding[:, 2],
                mode="markers",
                showlegend=False,
                marker=dict(size=4, color=rgb_text, opacity=0.85, symbol=RGB_CLASS_SYMBOLS[0]),
            )
        )
    else:
        labels_unique = np.unique(labels)
        _, symbol_map = _get_class_marker_maps(labels_unique)
        for lab in labels_unique:
            mask = labels == lab
            name = class_names[int(lab)] if class_names is not None and int(lab) < len(class_names) else str(lab)
            fig.add_trace(
                go.Scatter3d(
                    x=plot_embedding[mask, 0],
                    y=plot_embedding[mask, 1],
                    z=plot_embedding[mask, 2],
                    mode="markers",
                    name=name,
                    marker=dict(
                        size=4,
                        color=np.asarray(rgb_text, dtype=object)[mask].tolist(),
                        opacity=0.85,
                        symbol=symbol_map[lab],
                    ),
                )
            )

    fig.update_layout(
        title=f"{method.upper()} (3D)",
        legend_title_text="Class",
        margin=dict(l=0, r=0, b=0, t=40),
        scene=dict(
            xaxis=dict(title="R", range=[0, 255], tickvals=RGB_AXIS_TICKS),
            yaxis=dict(title="G", range=[0, 255], tickvals=RGB_AXIS_TICKS),
            zaxis=dict(title="B", range=[0, 255], tickvals=RGB_AXIS_TICKS),
            aspectmode="cube",
        ),
    )

    out_path = os.path.join(save_dir, f"{type}_{method}_3d.html")
    fig.write_html(out_path, include_plotlyjs="cdn")
    return embedding
