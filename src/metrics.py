"""Evaluation metrics written out by hand, as in Task 19 of the lab."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegressionScore:
    """Error of a price model, in dollars except for r2."""

    mae: float
    mse: float
    rmse: float
    r2: float


@dataclass(frozen=True)
class ClassificationScore:
    """Confusion-matrix counts and the four metrics that follow from them."""

    tn: int
    fp: int
    fn: int
    tp: int
    accuracy: float
    precision: float
    recall: float
    f1: float


def score_regression(actual: np.ndarray, predicted: np.ndarray) -> RegressionScore:
    """MAE, MSE, RMSE and R2 from the error array."""
    actual = np.asarray(actual, dtype=float)
    errors = actual - np.asarray(predicted, dtype=float)
    mse = float((errors**2).mean())
    total = float(((actual - actual.mean()) ** 2).sum())
    if total == 0:
        raise ValueError("R2 is undefined when every actual value is the same")
    return RegressionScore(
        mae=float(np.abs(errors).mean()),
        mse=mse,
        rmse=mse**0.5,
        r2=1 - float((errors**2).sum()) / total,
    )


def score_classification(actual: np.ndarray, predicted: np.ndarray) -> ClassificationScore:
    """Count TN, FP, FN and TP, then compute the metrics (0 when a denominator is 0)."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if len(actual) == 0:
        raise ValueError("Cannot score an empty set of predictions")
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return ClassificationScore(tn, fp, fn, tp, (tp + tn) / len(actual), precision, recall, f1)
