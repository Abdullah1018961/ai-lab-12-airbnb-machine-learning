"""5-fold cross-validation, to check that one lucky split did not decide the scores."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from classification import expensive_labels, knn_sample
from data import split_inputs_target

SEED = 42


def _row(model: str, metric: str, scores: pd.Series) -> dict[str, object]:
    # pandas std divides by n - 1, which is what the report's classification table used.
    return {"model": model, "metric": metric, "mean": scores.mean(), "std": scores.std()}


def cross_validate_models(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over five folds for four of the models."""
    X, prices = split_inputs_target(table)
    rows = []
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, model in (
        ("Multiple Linear", LinearRegression()),
        ("Decision Tree", DecisionTreeRegressor(max_depth=8, random_state=SEED)),
    ):
        scores = cross_validate(model, X, prices, cv=folds, scoring="r2")["test_score"]
        rows.append(_row(name, "R2", pd.Series(scores)))

    # The scaler sits inside the pipeline so it never sees the held-out fold.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    jobs = (
        ("Logistic Regression", logistic, X, expensive_labels(prices, prices.median())),
        ("KNN (k=5)", knn, *knn_sample(table)),
    )
    for name, model, inputs, labels in jobs:
        scores = cross_validate(model, inputs, labels, cv=folds, scoring=["accuracy", "f1"])
        rows.append(_row(name, "Accuracy", pd.Series(scores["test_accuracy"])))
        rows.append(_row(name, "F1", pd.Series(scores["test_f1"])))
    return pd.DataFrame(rows)
