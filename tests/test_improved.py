"""Checks for the improved version: no leakage, fair splits and the published numbers."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split

from classification import expensive_labels
from clustering import KScore, agreement, choose_k, drop_borough, fit_clusters, scale_table
from data import build_model_table, load_listings, split_inputs_target
from improved import LAB, LOCATION, boosting, split_three_ways, tune_classifiers, tune_threshold
from location import RARE, add_location, neighbourhood_encoder, with_location
from metrics import score_regression
from regression import split_prices

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def df():
    return load_listings(ROOT / "data" / "NYC_Airbnb_Cleaned.csv.gz")


@pytest.fixture(scope="module")
def table(df):
    return build_model_table(df)


@pytest.fixture(scope="module")
def inputs(df, table):
    lab_inputs, y = split_inputs_target(table)
    return add_location(lab_inputs, df), y, list(lab_inputs.columns)


@pytest.fixture(scope="module")
def saved():
    text = (ROOT / "assets" / "metrics.json").read_text(encoding="utf-8")
    return json.loads(text)["improved"]


def test_location_adds_three_columns_and_keeps_the_rows(inputs, table):
    X, _, columns = inputs
    assert X.shape == (len(table), len(columns) + 3)
    assert list(X.columns[-3:]) == ["latitude", "longitude", "neighbourhood"]


def test_missing_location_is_refused():
    df = pd.DataFrame({"latitude": [40.7, None], "longitude": [-74, -74], "neighbourhood": "A"})
    with pytest.raises(ValueError, match="latitude"):
        add_location(pd.DataFrame({"x": [1, 2]}), df)


def test_rare_and_unseen_neighbourhoods_share_one_column():
    train = pd.DataFrame({"neighbourhood": ["Harlem"] * RARE + ["SoHo"] * RARE + ["Tiny"] * 3})
    encoder = neighbourhood_encoder().fit(train)
    encoded = encoder.transform(pd.DataFrame({"neighbourhood": ["Harlem", "Tiny", "Never seen"]}))
    assert encoded.shape[1] == 3
    assert encoded[1].tolist() == encoded[2].tolist() == [0, 0, 1]


def test_pipeline_learns_neighbourhoods_from_training_rows_only():
    train = pd.DataFrame({"x": range(100), "neighbourhood": ["A"] * 50 + ["B"] * 50})
    test = pd.DataFrame({"x": range(60), "neighbourhood": ["Only in test"] * 60})
    model = with_location(LinearRegression()).fit(train, train["x"])
    model.predict(test)
    encoder = model[0].named_transformers_["neighbourhood"]
    assert encoder.categories_[0].tolist() == ["A", "B"]


def test_three_way_split_is_disjoint_and_reuses_the_lab_test_rows(inputs):
    X, y, _ = inputs
    parts = split_three_ways(X, y)
    train, validation, test = (set(part.index) for part, _ in parts)
    assert [len(train), len(validation), len(test)] == [26598, 8866, 8867]
    assert len(train | validation | test) == len(X)
    labels = expensive_labels(y, y.median())
    _, lab_test = train_test_split(X, test_size=0.2, random_state=42, stratify=labels)
    assert test == set(lab_test.index)


def test_threshold_does_not_depend_on_the_test_labels():
    rng = np.random.RandomState(0)
    parts = []
    for _ in range(3):
        x = rng.normal(size=(200, 1))
        parts.append((x, (x[:, 0] + rng.normal(size=200) > 0.5).astype(int)))
    honest = tune_threshold("a", LogisticRegression(), parts)
    parts[2] = (parts[2][0], 1 - parts[2][1])
    flipped = tune_threshold("b", LogisticRegression(), parts)
    assert honest.threshold == flipped.threshold
    assert honest.at_tuned.f1 != flipped.at_tuned.f1


def test_tuned_threshold_scores_match_the_saved_results(inputs, saved):
    for result, row in zip(tune_classifiers(*inputs), saved["threshold"], strict=True):
        assert result.name == row["name"]
        assert result.threshold == pytest.approx(row["threshold"], abs=0.02)
        assert result.at_default.f1 == pytest.approx(row["test_at_0.50"]["f1"], abs=0.003)
        assert result.at_tuned.f1 == pytest.approx(row["test_at_tuned"]["f1"], abs=0.003)


def test_location_helps_boosting_on_the_lab_split(inputs, saved):
    X, y, columns = inputs
    split = split_prices(X, y)
    lab = boosting().fit(split.X_train[columns], split.y_train)
    located = with_location(boosting()).fit(split.X_train, split.y_train)
    before = score_regression(split.y_test, lab.predict(split.X_test[columns]))
    after = score_regression(split.y_test, located.predict(split.X_test))
    assert after.mae < before.mae - 2
    row = next(r for r in saved["test_set"]
               if (r["model"], r["features"]) == ("Gradient Boosting", LOCATION))
    assert after.mae == pytest.approx(row["mae"], abs=0.1)


def test_saved_folds_reproduce_the_lab_and_improve_every_time(saved):
    rows = {(r["model"], r["features"]): r for r in saved["cross_validation"]}
    assert rows["Multiple Linear", LAB]["r2_mean"] == pytest.approx(0.483, abs=0.001)
    assert rows["Decision Tree", LAB]["r2_mean"] == pytest.approx(0.503, abs=0.001)
    for model in ("Multiple Linear", "Decision Tree", "Random Forest", "Gradient Boosting"):
        folds = zip(rows[model, LAB]["r2_folds"], rows[model, LOCATION]["r2_folds"], strict=True)
        assert all(after > before for before, after in folds)


def test_choose_k_ignores_tiny_clusters():
    scores = [KScore(2, 9.0, 0.30, 400), KScore(3, 8.0, 0.35, 50), KScore(4, 7.0, 0.50, 2)]
    assert choose_k(scores, listings=1000) == 3
    with pytest.raises(ValueError, match="large enough"):
        choose_k(scores[2:], listings=1000)


def test_agreement_ignores_the_cluster_numbers():
    boroughs = pd.Series(["a", "a", "b", "b"])
    assert agreement(np.array([1, 1, 0, 0]), boroughs) == 1.0
    assert agreement(np.array([0, 0, 0, 0]), boroughs) == 0.0


def test_clusters_stop_copying_boroughs_without_borough_columns(df, table):
    small = drop_borough(table)
    assert small.shape[1] == 8
    assert "price" in small
    before = agreement(fit_clusters(scale_table(table)), df["neighbourhood_group"])
    after = agreement(fit_clusters(scale_table(small)), df["neighbourhood_group"])
    assert before > 0.9
    assert after < 0.05
