"""Models 6 and 7: label a listing Affordable (0) or Expensive (1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from data import split_inputs_target
from metrics import ClassificationScore, score_classification

SEED = 42
KNN_SAMPLE = 15_000


@dataclass(frozen=True)
class LogisticResult:
    """Test labels, predicted probabilities and scores of the logistic model."""

    model: LogisticRegression
    y_test: np.ndarray
    probabilities: np.ndarray
    score: ClassificationScore
    auc: float


def expensive_labels(prices: pd.Series, median: float) -> pd.Series:
    """1 when the price is above the median, otherwise 0."""
    return (prices > median).astype(int)


def _scaled_split(X: pd.DataFrame, labels: pd.Series):
    """Stratified 80/20 split; the scaler learns from the training part only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), y_train, y_test


def fit_logistic(table: pd.DataFrame) -> LogisticResult:
    """Model 6: logistic regression on all listings."""
    X, prices = split_inputs_target(table)
    X_train, X_test, y_train, y_test = _scaled_split(X, expensive_labels(prices, prices.median()))
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    return LogisticResult(
        model=model,
        y_test=y_test.to_numpy(),
        probabilities=probabilities,
        score=score_classification(y_test, model.predict(X_test)),
        auc=float(roc_auc_score(y_test, probabilities)),
    )


def knn_sample(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """A 15,000-row sample for KNN, labelled with the median price of the full table."""
    sample = table.sample(n=min(KNN_SAMPLE, len(table)), random_state=SEED)
    X, prices = split_inputs_target(sample)
    return X, expensive_labels(prices, table["price"].median())


def knn_accuracy(table: pd.DataFrame, k_values: tuple[int, ...] = (1, 3, 5, 7, 9)):
    """Model 7: KNN test accuracy for each number of neighbours."""
    X_train, X_test, y_train, y_test = _scaled_split(*knn_sample(table))
    scores: dict[int, float] = {}
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        scores[k] = score_classification(y_test, model.predict(X_test)).accuracy
    return scores


def threshold_curve(actual: np.ndarray, probabilities: np.ndarray):
    """F1 for 91 probability thresholds between 0.05 and 0.95."""
    thresholds = np.linspace(0.05, 0.95, 91)
    f1s = np.array(
        [score_classification(actual, (probabilities >= t).astype(int)).f1 for t in thresholds]
    )
    return thresholds, f1s


def best_threshold(actual: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """The threshold with the highest F1, and that F1."""
    thresholds, f1s = threshold_curve(actual, probabilities)
    best = int(np.argmax(f1s))
    return float(thresholds[best]), float(f1s[best])
