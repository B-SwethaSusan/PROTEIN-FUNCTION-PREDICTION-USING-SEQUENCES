"""
Visualization utilities for Protein Function Prediction.

Provides publication-quality plots for:
  - Training curves (loss, F_max, AUROC)
  - Confusion / prediction heatmaps
  - t-SNE / UMAP of protein embeddings
  - GO term frequency distributions
  - Per-term performance analysis
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def plot_training_curves(
    history_path: str,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """
    Plot training loss, validation F_max, and AUROC curves.

    Args:
        history_path: path to training_history.json
        save_path: if provided, save figure
        show: whether to display the plot
    """
    import matplotlib.pyplot as plt

    with open(history_path) as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_fmax = [h["val_fmax"] for h in history]
    val_auroc = [h.get("val_micro_auroc", 0) for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Training loss
    axes[0].plot(epochs, train_loss, "b-", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Training Loss", fontsize=12)
    axes[0].set_title("Training Loss", fontsize=14)
    axes[0].grid(True, alpha=0.3)

    # Validation F_max
    axes[1].plot(epochs, val_fmax, "g-", linewidth=2)
    best_idx = np.argmax(val_fmax)
    axes[1].axvline(x=epochs[best_idx], color="r", linestyle="--", alpha=0.5)
    axes[1].scatter([epochs[best_idx]], [val_fmax[best_idx]], color="r", s=100, zorder=5)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("F_max", fontsize=12)
    axes[1].set_title(f"Validation F_max (best: {val_fmax[best_idx]:.4f})", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    # Validation AUROC
    axes[2].plot(epochs, val_auroc, "m-", linewidth=2)
    axes[2].set_xlabel("Epoch", fontsize=12)
    axes[2].set_ylabel("Micro AUROC", fontsize=12)
    axes[2].set_title("Validation AUROC", fontsize=14)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Training curves saved to {save_path}")
    if show:
        plt.show()
    plt.close()


def plot_label_distribution(
    labels: np.ndarray,
    label_names: Optional[List[str]] = None,
    top_k: int = 30,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """Plot the distribution of label frequencies (top-K most common)."""
    import matplotlib.pyplot as plt

    freqs = labels.sum(axis=0)
    sorted_idx = np.argsort(freqs)[::-1][:top_k]

    names = []
    for i in sorted_idx:
        if label_names and i < len(label_names):
            names.append(label_names[i])
        else:
            names.append(f"Label_{i}")

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(sorted_idx)), freqs[sorted_idx], color="steelblue", alpha=0.8)
    ax.set_xticks(range(len(sorted_idx)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Number of Proteins", fontsize=12)
    ax.set_title(f"Top-{top_k} Most Frequent Function Labels", fontsize=14)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_prediction_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Optional[List[str]] = None,
    top_k: int = 20,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """Plot a heatmap comparing true vs predicted labels."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Select most frequent labels
    freqs = y_true.sum(axis=0)
    top_idx = np.argsort(freqs)[::-1][:top_k]

    true_sub = y_true[:50, top_idx]  # First 50 proteins
    pred_sub = y_pred[:50, top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))

    names = []
    for i in top_idx:
        if label_names and i < len(label_names):
            names.append(label_names[i][:15])
        else:
            names.append(f"L{i}")

    sns.heatmap(true_sub, ax=axes[0], cmap="Blues", xticklabels=names,
                yticklabels=False, cbar_kws={"label": "Ground Truth"})
    axes[0].set_title("Ground Truth", fontsize=14)
    axes[0].set_xlabel("GO Terms")

    sns.heatmap(pred_sub, ax=axes[1], cmap="Reds", xticklabels=names,
                yticklabels=False, cbar_kws={"label": "Predicted Prob"})
    axes[1].set_title("Predictions", fontsize=14)
    axes[1].set_xlabel("GO Terms")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_embedding_tsne(
    embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    n_components: int = 2,
    perplexity: float = 30.0,
    save_path: Optional[str] = None,
    show: bool = True,
    max_samples: int = 5000,
):
    """
    Visualise protein embeddings using t-SNE.

    If labels are provided, color by most frequent label.
    """
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    n = min(len(embeddings), max_samples)
    idx = np.random.choice(len(embeddings), n, replace=False)
    emb_sub = embeddings[idx]

    logger.info(f"Running t-SNE on {n} embeddings...")
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    coords = tsne.fit_transform(emb_sub)

    fig, ax = plt.subplots(figsize=(10, 10))

    if labels is not None:
        # Color by top label
        lab_sub = labels[idx]
        top_label = lab_sub.argmax(axis=1)
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=top_label, cmap="tab20", s=5, alpha=0.6,
        )
        plt.colorbar(scatter, ax=ax, label="Primary Label ID")
    else:
        ax.scatter(coords[:, 0], coords[:, 1], s=5, alpha=0.6, color="steelblue")

    ax.set_title("t-SNE of Protein Embeddings", fontsize=14)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_per_term_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Optional[List[str]] = None,
    top_k: int = 30,
    save_path: Optional[str] = None,
    show: bool = True,
):
    """Plot per-term AUROC for the top-K most frequent terms."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score

    freqs = y_true.sum(axis=0)
    top_idx = np.argsort(freqs)[::-1][:top_k]

    aurocs = []
    names = []
    for i in top_idx:
        try:
            auc = roc_auc_score(y_true[:, i], y_pred[:, i])
        except Exception:
            auc = 0.5
        aurocs.append(auc)
        if label_names and i < len(label_names):
            names.append(label_names[i])
        else:
            names.append(f"Label_{i}")

    # Sort by AUROC
    sorted_pairs = sorted(zip(aurocs, names), reverse=True)
    aurocs = [p[0] for p in sorted_pairs]
    names = [p[1] for p in sorted_pairs]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["green" if a > 0.8 else "orange" if a > 0.6 else "red" for a in aurocs]
    ax.barh(range(len(aurocs)), aurocs, color=colors, alpha=0.8)
    ax.set_yticks(range(len(aurocs)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("AUROC", fontsize=12)
    ax.set_title(f"Per-Term AUROC (top {top_k} terms)", fontsize=14)
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_sequence_length_distribution(
    records: List[Dict],
    save_path: Optional[str] = None,
    show: bool = True,
):
    """Plot histogram of protein sequence lengths."""
    import matplotlib.pyplot as plt

    lengths = [r["length"] for r in records]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lengths, bins=50, color="steelblue", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Sequence Length (amino acids)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Protein Sequence Length Distribution (n={len(lengths):,})", fontsize=14)
    ax.axvline(x=np.median(lengths), color="red", linestyle="--",
               label=f"Median: {np.median(lengths):.0f}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
