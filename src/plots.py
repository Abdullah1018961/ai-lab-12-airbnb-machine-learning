"""Figures for the README, drawn from the results of a full run."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from classification import LogisticResult, best_threshold, threshold_curve
from clustering import KScore
from regression import FittedModel

TEAL, INDIGO, AMBER, RED, SLATE = "#0f766e", "#4f46e5", "#f59e0b", "#ef4444", "#64748b"
INK = "#1e293b"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.family": "DejaVu Sans",  # ships with matplotlib, so figures match on every machine
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "xtick.color": SLATE,
        "ytick.color": SLATE,
    }
)


def save_figure(fig: plt.Figure, path: Path, tight: bool = True) -> Path:
    """Write the figure on a white background and close it."""
    if tight:
        fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_regression(models: dict[str, FittedModel], actual: pd.Series, path: Path) -> Path:
    """MAE and R2 of each model, and the best model's predictions against real prices."""
    ranked = sorted(models.items(), key=lambda item: item[1].score.mae, reverse=True)
    names = [name for name, _ in ranked]
    best_name, best = ranked[-1]
    colours = [TEAL if name == best_name else SLATE for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), width_ratios=[1, 1, 1.15])
    maes = [fitted.score.mae for _, fitted in ranked]
    r2s = [fitted.score.r2 for _, fitted in ranked]
    bars = axes[0].barh(names, maes, color=colours, height=0.62)
    axes[0].bar_label(bars, labels=[f"${value:.2f}" for value in maes], padding=4)
    axes[0].set_title("MAE (lower is better)")
    bars = axes[1].barh(names, r2s, color=colours, height=0.62)
    axes[1].bar_label(bars, labels=[f"{value:.3f}" for value in r2s], padding=4)
    axes[1].set_title("R² (higher is better)")
    axes[1].set_yticklabels([])
    for ax in axes[:2]:
        ax.margins(x=0.18)
    axes[2].scatter(actual, best.predictions, s=4, alpha=0.25, color=TEAL, linewidths=0)
    axes[2].plot([0, 280], [0, 280], color=RED, ls="--", lw=1.4)
    axes[2].text(262, 268, "perfect", ha="right", color=INK, fontsize=9)
    axes[2].set_title(f"{best_name}: predicted vs actual")
    axes[2].set_xlabel("Actual price ($)")
    axes[2].set_ylabel("Predicted price ($)")
    return save_figure(fig, path)


def plot_importance(model, columns: pd.Index, path: Path) -> Path:
    """Which inputs the random forest used most."""
    values = pd.Series(model.feature_importances_, index=columns).sort_values()
    values.index = [
        name.replace("room_type_", "room: ").replace("neighbourhood_group_", "borough: ")
        for name in values.index
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(values.index, values, color=TEAL, height=0.65)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=4)
    ax.set_title("Random forest feature importance")
    ax.margins(x=0.1)
    return save_figure(fig, path)


def plot_classification(result: LogisticResult, knn: dict[int, float], path: Path) -> Path:
    """Confusion matrix, ROC curve, F1 by threshold and KNN accuracy by k."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    score = result.score
    counts = np.array([[score.tn, score.fp], [score.fn, score.tp]])
    ax = axes[0, 0]
    ax.imshow(counts, cmap="Purples", vmin=0, vmax=counts.max() * 1.15)
    for (row, column), count in np.ndenumerate(counts):
        colour = "white" if count > counts.max() / 2 else INK
        ax.text(column, row, f"{count:,}", ha="center", va="center", color=colour, fontsize=14)
    labels = ["Affordable", "Expensive"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels, rotation=90, va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Logistic regression: confusion matrix")

    ax = axes[0, 1]
    false_rate, true_rate, _ = roc_curve(result.y_test, result.probabilities)
    ax.plot(false_rate, true_rate, color=INDIGO, lw=2)
    ax.plot([0, 1], [0, 1], color=SLATE, ls="--", lw=1.2)
    ax.text(0.3, 0.62, f"AUC = {result.auc:.3f}", fontsize=12)
    ax.text(0.62, 0.53, "random guess", color=SLATE)
    ax.set_title("Logistic regression: ROC curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")

    ax = axes[1, 0]
    thresholds, f1s = threshold_curve(result.y_test, result.probabilities)
    best, best_f1 = best_threshold(result.y_test, result.probabilities)
    ax.plot(thresholds, f1s, color=INDIGO, lw=2)
    ax.axvline(best, color=RED, ls="--", lw=1.4)
    ax.text(best + 0.02, 0.1, f"best threshold {best:.2f}\nF1 = {best_f1:.3f}")
    ax.set_ylim(0, 0.9)
    ax.set_title("F1 score by probability threshold")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1")

    ax = axes[1, 1]
    ax.plot(list(knn), list(knn.values()), color=INDIGO, marker="o", lw=2)
    for k, accuracy in knn.items():
        ax.annotate(f"{accuracy:.3f}", (k, accuracy), xytext=(6, -14), textcoords="offset points")
    ax.set_xticks(list(knn))
    ax.set_ylim(0.73, 0.82)
    ax.margins(x=0.1)
    ax.set_title("KNN: accuracy by number of neighbours")
    ax.set_xlabel("k (neighbours)")
    ax.set_ylabel("Accuracy")
    return save_figure(fig, path)


def plot_k_choice(scores: list[KScore], path: Path) -> Path:
    """Inertia and silhouette for each number of clusters."""
    k_values = [score.k for score in scores]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(k_values, [score.inertia for score in scores], color=INDIGO, marker="o", lw=2)
    axes[0].set_title("Elbow method (inertia)")
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    axes[1].plot(k_values, [score.silhouette for score in scores], color=TEAL, marker="o", lw=2)
    axes[1].set_title("Silhouette score")
    for ax in axes:
        ax.set_xlabel("Number of clusters k")
    return save_figure(fig, path)


def plot_clusters(
    points: np.ndarray, clusters: np.ndarray, summary: pd.DataFrame, kept: float, path: Path
) -> Path:
    """The four clusters on the first two PCA axes (same 3,000-point sample as the lab)."""
    size = min(3000, len(points))
    chosen = np.random.RandomState(42).choice(len(points), size, replace=False)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for cluster, colour in zip(summary.index, (INDIGO, AMBER, TEAL, RED), strict=True):
        part = chosen[clusters[chosen] == cluster]
        row = summary.loc[cluster]
        label = f"{cluster}: {row['listings']:,} listings, mostly {row['main_borough']}"
        ax.scatter(*points[part].T, s=9, alpha=0.7, color=colour, linewidths=0, label=label)
    left, right, bottom, top = -4, 6, -3, 10
    x, y = points[chosen].T
    hidden = int(((x < left) | (x > right) | (y < bottom) | (y > top)).sum())
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.legend(markerscale=2.5, frameon=False, loc="upper right")
    ax.set_title(f"K-Means clusters, PCA view ({size:,} sampled listings, {hidden} off the chart)")
    ax.set_xlabel(f"PC1 (PC1 and PC2 together keep {kept:.0%} of the variance)")
    ax.set_ylabel("PC2")
    return save_figure(fig, path)
