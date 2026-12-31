"""Improved version, step 2: gradient boosting, fair comparisons and a validated threshold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from classification import best_threshold, expensive_labels, threshold_curve
from location import with_location
from metrics import ClassificationScore, RegressionScore, score_classification, score_regression
from regression import split_prices

SEED = 42
LAB, LOCATION = "lab features", "with location"


@dataclass(frozen=True)
class PriceResult:
    """Test-set predictions and score of one model with one set of features."""

    model: str
    features: str
    predictions: np.ndarray
    score: RegressionScore


@dataclass(frozen=True)
class ThresholdResult:
    """Validation F1 curve, chosen threshold, and test scores before and after tuning."""

    name: str
    thresholds: np.ndarray
    f1_curve: np.ndarray
    threshold: float
    validation_f1: float
    at_default: ClassificationScore
    at_tuned: ClassificationScore


def random_forest(trees: int = 100) -> RandomForestRegressor:
    """The lab's forest, with unchanged settings."""
    return RandomForestRegressor(n_estimators=trees, max_depth=12, random_state=SEED, n_jobs=-1)


def boosting() -> HistGradientBoostingRegressor:
    """Small trees added one after another, each correcting the errors left by the others.

    The settings are the scikit-learn defaults, so nothing was tuned.
    """
    return HistGradientBoostingRegressor(random_state=SEED)


def compare_on_test(X: pd.DataFrame, y: pd.Series, columns: list[str], trees: int = 100):
    """Forest and boosting, each with the lab columns and with location added.

    Changing one thing at a time shows how much comes from the features and how much
    from the model. The split is the one used in the lab.
    """
    split = split_prices(X, y)
    results = []
    for name, model in (("Random Forest", random_forest(trees)), ("Gradient Boosting", boosting())):
        for features in (LAB, LOCATION):
            used = columns if features == LAB else list(X.columns)
            fitted = with_location(model) if features == LOCATION else model
            fitted.fit(split.X_train[used], split.y_train)
            predictions = fitted.predict(split.X_test[used])
            score = score_regression(split.y_test, predictions)
            results.append(PriceResult(name, features, predictions, score))
    return results


def _cv_row(name: str, features: str, model, X, y, folds) -> dict[str, object]:
    scores = cross_validate(model, X, y, cv=folds, scoring=["r2", "neg_mean_absolute_error"])
    r2, mae = pd.Series(scores["test_r2"]), -pd.Series(scores["test_neg_mean_absolute_error"])
    return {
        "model": name,
        "features": features,
        "r2_mean": r2.mean(),
        "r2_std": r2.std(),
        "mae_mean": mae.mean(),
        "r2_folds": r2.tolist(),
    }


def cross_validate_prices(X: pd.DataFrame, y: pd.Series, columns: list[str]) -> pd.DataFrame:
    """R2 and MAE of four models with both feature sets, on the same five folds as the lab."""
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    models: dict[str, BaseEstimator] = {
        "Multiple Linear": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=SEED),
        "Random Forest": random_forest(),
        "Gradient Boosting": boosting(),
    }
    rows = []
    for name, model in models.items():
        rows.append(_cv_row(name, LAB, model, X[columns], y, folds))
        rows.append(_cv_row(name, LOCATION, with_location(model), X, y, folds))
    return pd.DataFrame(rows)


def cross_validate_new_hosts(
    X: pd.DataFrame, y: pd.Series, columns: list[str], hosts: pd.Series
) -> pd.DataFrame:
    """Boosting again, but no host appears in both the training and the held-out part.

    One host can own several listings in one building. With random folds the model could
    recognise the building, so this checks that location also helps for unknown hosts.
    """
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, hosts))
    return pd.DataFrame(
        [
            _cv_row("Gradient Boosting", LAB, boosting(), X[columns], y, folds),
            _cv_row("Gradient Boosting", LOCATION, with_location(boosting()), X, y, folds),
        ]
    )


def split_three_ways(X: pd.DataFrame, prices: pd.Series):
    """60% train, 20% validation, 20% test. The test rows are the same as in the lab.

    "Expensive" means above the median price of the training rows.
    """
    lab_labels = expensive_labels(prices, prices.median())  # only used to stratify the lab split
    rest, test = train_test_split(X.index, test_size=0.2, random_state=SEED, stratify=lab_labels)
    train, validation = train_test_split(
        rest, test_size=0.25, random_state=SEED, stratify=lab_labels[rest]
    )
    labels = expensive_labels(prices, prices[train].median())
    return [(X.loc[rows], labels[rows].to_numpy()) for rows in (train, validation, test)]


def tune_threshold(name: str, model, parts) -> ThresholdResult:
    """Fit on train, choose the threshold on validation, then score the test rows once."""
    (X_train, y_train), (X_validation, y_validation), (X_test, y_test) = parts
    model.fit(X_train, y_train)
    validation = model.predict_proba(X_validation)[:, 1]
    thresholds, f1s = threshold_curve(y_validation, validation)
    threshold, f1 = best_threshold(y_validation, validation)
    test = model.predict_proba(X_test)[:, 1]
    return ThresholdResult(
        name=name,
        thresholds=thresholds,
        f1_curve=f1s,
        threshold=threshold,
        validation_f1=f1,
        at_default=score_classification(y_test, (test >= 0.5).astype(int)),
        at_tuned=score_classification(y_test, (test >= threshold).astype(int)),
    )


def tune_classifiers(X: pd.DataFrame, prices: pd.Series, columns: list[str]):
    """Threshold tuning for logistic regression (both feature sets) and gradient boosting."""
    parts = split_three_ways(X, prices)
    lab_parts = [(inputs[columns], labels) for inputs, labels in parts]
    logistic = LogisticRegression(max_iter=1000)
    boosted = HistGradientBoostingClassifier(random_state=SEED)
    return [
        tune_threshold(
            f"Logistic, {LAB}", make_pipeline(StandardScaler(), logistic), lab_parts
        ),
        tune_threshold(
            f"Logistic, {LOCATION}", with_location(StandardScaler(), logistic), parts
        ),
        tune_threshold(f"Boosting, {LOCATION}", with_location(boosted), parts),
    ]
