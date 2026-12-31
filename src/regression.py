"""Models 1 to 5: predict the nightly price."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor

from data import NUMERIC
from metrics import RegressionScore, score_regression

SEED = 42


@dataclass(frozen=True)
class FittedModel:
    """A trained model with its test-set predictions and score."""

    model: object
    predictions: np.ndarray
    score: RegressionScore


@dataclass(frozen=True)
class PriceSplit:
    """80% training and 20% testing data for the price models."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_prices(X: pd.DataFrame, y: pd.Series) -> PriceSplit:
    """Make the fixed 80/20 split used for every regression model."""
    return PriceSplit(*train_test_split(X, y, test_size=0.2, random_state=SEED))


def _fit(model, X_train, X_test, split: PriceSplit) -> FittedModel:
    model.fit(X_train, split.y_train)
    predictions = model.predict(X_test)
    return FittedModel(model, predictions, score_regression(split.y_test, predictions))


def fit_simple_linear(split: PriceSplit) -> FittedModel:
    """Model 1: price from minimum_nights only."""
    column = ["minimum_nights"]
    return _fit(LinearRegression(), split.X_train[column], split.X_test[column], split)


def fit_multiple_linear(split: PriceSplit) -> FittedModel:
    """Model 2: price from all 11 input columns."""
    return _fit(LinearRegression(), split.X_train, split.X_test, split)


def fit_polynomial(split: PriceSplit) -> FittedModel:
    """Model 3: degree-2 terms of the numeric columns plus the 0/1 columns as they are."""
    poly = PolynomialFeatures(degree=2)
    train = np.hstack(
        [poly.fit_transform(split.X_train[NUMERIC]), split.X_train.drop(columns=NUMERIC)]
    )
    test = np.hstack([poly.transform(split.X_test[NUMERIC]), split.X_test.drop(columns=NUMERIC)])
    return _fit(LinearRegression(), train, test, split)


def fit_decision_tree(split: PriceSplit) -> FittedModel:
    """Model 4: one tree, limited to depth 8 to control overfitting."""
    model = DecisionTreeRegressor(max_depth=8, random_state=SEED)
    return _fit(model, split.X_train, split.X_test, split)


def fit_random_forest(split: PriceSplit, n_estimators: int = 100) -> FittedModel:
    """Model 5: the average of 100 trees of depth 12."""
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=12, random_state=SEED, n_jobs=-1
    )
    return _fit(model, split.X_train, split.X_test, split)


def fit_all(split: PriceSplit, include_forest: bool = True) -> dict[str, FittedModel]:
    """Train the five models in lab order. The forest can be skipped for a quick run."""
    models = {
        "Simple Linear": fit_simple_linear(split),
        "Multiple Linear": fit_multiple_linear(split),
        "Polynomial (deg 2)": fit_polynomial(split),
        "Decision Tree": fit_decision_tree(split),
    }
    if include_forest:
        models["Random Forest"] = fit_random_forest(split)
    return models
