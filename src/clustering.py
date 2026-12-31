"""Model 8: group similar listings with K-Means and view them with PCA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42


@dataclass(frozen=True)
class KScore:
    """How well one value of k fits: lower inertia and higher silhouette are better."""

    k: int
    inertia: float
    silhouette: float


def scale_table(table: pd.DataFrame) -> np.ndarray:
    """Standardise the features and the price so each column counts equally."""
    return StandardScaler().fit_transform(table)


def score_k_values(scaled: np.ndarray, k_values: range = range(2, 9)) -> list[KScore]:
    """Inertia (elbow method) and silhouette (5,000-row sample) for each k."""
    scores = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = model.fit_predict(scaled)
        silhouette = silhouette_score(
            scaled, labels, sample_size=min(5000, len(scaled)), random_state=SEED
        )
        scores.append(KScore(k, float(model.inertia_), float(silhouette)))
    return scores


def fit_clusters(scaled: np.ndarray, k: int = 4) -> np.ndarray:
    """Cluster number of every listing."""
    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(scaled)


def summarise_clusters(
    table: pd.DataFrame, clusters: np.ndarray, boroughs: pd.Series
) -> pd.DataFrame:
    """Size, mean values and most common borough of each cluster."""
    columns = ["price", "minimum_nights", "number_of_reviews", "availability_365"]
    groups = table[columns].groupby(clusters)
    summary = groups.mean().round(1)
    summary.insert(0, "listings", groups.size())
    by_cluster = boroughs.loc[table.index].groupby(clusters)
    summary["main_borough"] = by_cluster.agg(lambda names: names.value_counts().index[0])
    summary["borough_share"] = by_cluster.agg(
        lambda names: names.value_counts(normalize=True).iloc[0]
    ).round(3)
    summary.index.name = "cluster"
    return summary


def project_2d(scaled: np.ndarray) -> tuple[np.ndarray, float]:
    """PCA coordinates for plotting, and the share of variance two axes keep."""
    pca = PCA(n_components=2, random_state=SEED)
    points = pca.fit_transform(scaled)
    return points, float(pca.explained_variance_ratio_.sum())
