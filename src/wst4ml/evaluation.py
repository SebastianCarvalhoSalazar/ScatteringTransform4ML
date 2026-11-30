"""Metrics and plots.

``classification_report`` is always called with an explicit, sorted ``labels``
list. The original code passed ``target_names=df["label"].unique()`` (order of
appearance) while scikit-learn orders rows by sorted label, so per-class rows
were attributed to the wrong class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None) -> dict:
    labels = sorted(labels if labels is not None else set(y_true) | set(y_pred))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "labels": list(labels),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def text_report(y_true, y_pred, labels=None) -> str:
    labels = sorted(labels if labels is not None else set(y_true) | set(y_pred))
    return classification_report(y_true, y_pred, labels=labels, digits=3, zero_division=0)


def summarise(values: Sequence[float]) -> dict[str, float]:
    """Mean, std and a normal-approximation 95% interval over CV folds."""
    v = np.asarray(values, dtype=float)
    half = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "ci95_low": float(v.mean() - half),
        "ci95_high": float(v.mean() + half),
        "n_folds": int(len(v)),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (e.g. test-set accuracy)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(centre - half), float(centre + half))


def ood_metrics(in_dist: np.ndarray, out_dist: np.ndarray, threshold: float) -> dict[str, Any]:
    """Detection quality of "NN distance > threshold" as an out-of-distribution flag."""
    in_dist, out_dist = np.asarray(in_dist), np.asarray(out_dist)
    scores = np.concatenate([in_dist, out_dist])
    is_ood = np.concatenate([np.zeros(len(in_dist)), np.ones(len(out_dist))])
    return {
        "auroc": float(roc_auc_score(is_ood, scores)),
        "threshold": float(threshold),
        "in_distribution_flagged_rate": float((in_dist > threshold).mean()),
        "out_of_distribution_detected_rate": float((out_dist > threshold).mean()),
        "n_in": int(len(in_dist)),
        "n_out": int(len(out_dist)),
    }


def plot_confusion_matrix(
    cm, labels, title="Confusion matrix", path=None, xlabel="Predicted", ylabel="True", colorbar=True, figsize=(6.4, 5.2)
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    if colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


def calibration_metrics(y_true: Sequence[str], proba: np.ndarray, classes: Sequence[str], n_bins: int = 10) -> dict:
    """Expected calibration error (top-label, equal-width bins), multiclass Brier score and log loss."""
    from sklearn.metrics import log_loss

    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    onehot = (y_true[:, None] == classes[None, :]).astype(float)
    conf = proba.max(axis=1)
    correct = classes[proba.argmax(axis=1)] == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {
        "ece": float(ece),
        "brier": float(((proba - onehot) ** 2).sum(axis=1).mean()),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-15, 1), labels=classes)),
        "mean_confidence": float(conf.mean()),
    }
