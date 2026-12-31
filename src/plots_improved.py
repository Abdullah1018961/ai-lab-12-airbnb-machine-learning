"""Figures for the improved version: location, threshold tuning and clusters without borough."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from clustering import KScore
from improved import LAB, LOCATION, PriceResult, ThresholdResult
from plots import INDIGO, INK, RED, SLATE, TEAL, save_figure

# Red = priced too low by the model, teal = priced too high, grey = about right.
ERRORS = LinearSegmentedColormap.from_list("errors", [TEAL, "#e2e8f0", RED])


def _pairs(ax: plt.Axes, names: list[str], before: list[float], after: list[float]) -> None:
    """One line per name, from a grey dot (before) to a teal dot (after)."""
    rows = range(len(names))
    ax.hlines(rows, before, after, color="#cbd5e1", lw=3, zorder=1)
    ax.scatter(before, rows, color=SLATE, s=55, zorder=2)
    ax.scatter(after, rows, color=TEAL, s=55, zorder=2)
    for row, old, new in zip(rows, before, after, strict=True):
        side = 1 if new >= old else -1  # write each number on the outer side of its dot
        for value, direction, colour in ((old, -side, SLATE), (new, side, TEAL)):
            ax.annotate(f"{value:.3f}", (value, row), xytext=(9 * direction, 0),
                        textcoords="offset points", va="center", color=colour,
                        ha="left" if direction > 0 else "right")
    ax.set_yticks(rows, names)
    ax.set_ylim(-0.5, len(names) - 0.4)
    ax.margins(x=0.28)


def plot_location(
    folds: pd.DataFrame, results: list[PriceResult], actual: pd.Series, X: pd.DataFrame, path: Path
) -> Path:
    """Cross-validated R2 before and after, and where in the city the forest is wrong."""
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.4), width_ratios=[0.95, 1, 1], layout="constrained"
    )
    wide = folds.pivot(index="model", columns="features", values="r2_mean").sort_values(LOCATION)
    _pairs(axes[0], list(wide.index), list(wide[LAB]), list(wide[LOCATION]))
    axes[0].set_title("R² in 5-fold cross-validation")
    axes[0].set_xlabel("grey: lab features, teal: with location")

    places = X.loc[actual.index]
    forests = {r.features: r for r in results if r.model == "Random Forest"}
    for ax, features in zip(axes[1:], (LAB, LOCATION), strict=True):
        cells = ax.hexbin(
            places["longitude"], places["latitude"], C=actual - forests[features].predictions,
            gridsize=45, mincnt=5, cmap=ERRORS, vmin=-50, vmax=50, linewidths=0.2,
        )
        ax.set_xlim(-74.05, -73.75)
        ax.set_ylim(40.56, 40.89)
        ax.set_aspect(1.32)  # one degree of latitude is longer than one of longitude here
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(f"Forest, {features}")
    bar = fig.colorbar(cells, ax=axes[1:], shrink=0.75)
    bar.outline.set_visible(False)
    bar.set_label("mean actual - predicted price ($)\nin areas with 5+ test listings")
    return save_figure(fig, path, tight=False)


def plot_threshold(results: list[ThresholdResult], path: Path) -> Path:
    """F1 on the validation rows by threshold, and test F1 at 0.50 and at the chosen value."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for result, colour in zip(results, (SLATE, INDIGO, TEAL), strict=True):
        axes[0].plot(result.thresholds, result.f1_curve, color=colour, lw=2, label=result.name)
        axes[0].scatter(result.threshold, result.validation_f1, color=colour, s=50, zorder=3)
    axes[0].axvline(0.5, color=RED, ls="--", lw=1.2)
    axes[0].text(0.51, 0.665, "default 0.50", color=INK, fontsize=9)
    axes[0].set_xlim(0.1, 0.8)
    axes[0].set_ylim(0.65, 0.84)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    axes[0].set_title("Choosing the threshold: validation F1")
    axes[0].set_xlabel("Threshold (dot = chosen)")
    axes[0].set_ylabel("F1")
    _pairs(
        axes[1],
        [result.name for result in results],
        [result.at_default.f1 for result in results],
        [result.at_tuned.f1 for result in results],
    )
    axes[1].set_title("Result: test F1")
    axes[1].set_xlabel("grey: threshold 0.50, teal: tuned threshold")
    return save_figure(fig, path)


def _share_table(ax: plt.Axes, clusters: np.ndarray, groups: pd.Series, title: str) -> None:
    """Heatmap: what share of each cluster belongs to each group."""
    shares = pd.crosstab(clusters, groups.to_numpy(), normalize="index")
    ax.imshow(shares, cmap=LinearSegmentedColormap.from_list("share", ["#f8fafc", INDIGO]),
              vmin=0, vmax=1, aspect="auto")
    for (row, column), share in np.ndenumerate(shares.to_numpy()):
        ax.text(column, row, f"{share:.0%}", ha="center", va="center",
                color="white" if share > 0.55 else INK)
    ax.set_xticks(range(shares.shape[1]), [name.replace(" ", "\n", 1) for name in shares.columns])
    ax.set_yticks(range(len(shares)), [f"cluster {name}" for name in shares.index])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title)


def plot_borough_effect(
    k_scores: list[KScore], k: int, before: np.ndarray, after: np.ndarray,
    df: pd.DataFrame, path: Path,
) -> Path:
    """How the clusters line up with boroughs and room types, and how k was chosen."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    borough, room = df["neighbourhood_group"], df["room_type"]
    _share_table(axes[0, 0], before, borough, "Lab version: clusters copy the boroughs")
    _share_table(axes[0, 1], after, borough, "Without borough: boroughs are mixed")
    _share_table(axes[1, 0], after, room, "Without borough: room type now leads")
    ax = axes[1, 1]
    ax.plot([s.k for s in k_scores], [s.silhouette for s in k_scores], color=TEAL, lw=2)
    listings = len(after)
    for score in k_scores:
        fits = score.smallest >= 0.01 * listings
        ax.scatter(score.k, score.silhouette, s=60, zorder=3, edgecolors=TEAL,
                   color=TEAL if fits else "white")
    chosen = next(s for s in k_scores if s.k == k)
    ax.annotate(f"chosen: k = {k}", (k, chosen.silhouette), xytext=(4, -24),
                textcoords="offset points", color=INK, fontweight="bold")
    ax.set_xlabel("k (hollow: a cluster is smaller than 1% of the listings)")
    ax.set_title("Silhouette without borough")
    return save_figure(fig, path)
