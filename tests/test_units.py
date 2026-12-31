"""Fast checks on small hand-made inputs."""

import numpy as np
import pandas as pd
import pytest

from classification import best_threshold, expensive_labels
from clustering import fit_clusters, scale_table, score_k_values
from data import build_model_table, load_listings
from metrics import score_classification, score_regression


def make_listings(rows: int = 60) -> pd.DataFrame:
    rng = np.random.RandomState(0)
    rooms = ["Entire home/apt", "Private room", "Shared room"]
    boroughs = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
    return pd.DataFrame(
        {
            "room_type": [rooms[i % 3] for i in range(rows)],
            "neighbourhood_group": [boroughs[i % 5] for i in range(rows)],
            "minimum_nights": rng.randint(1, 30, rows),
            "number_of_reviews": rng.randint(0, 100, rows),
            "reviews_per_month": rng.rand(rows),
            "calculated_host_listings_count": rng.randint(1, 5, rows),
            "availability_365": rng.randint(0, 365, rows),
            "latitude": rng.uniform(40.5, 40.9, rows),
            "longitude": rng.uniform(-74.2, -73.7, rows),
            "neighbourhood": [f"Area {i % 5}" for i in range(rows)],
            "price": rng.randint(10, 277, rows),
        }
    )


def test_one_hot_encoding_drops_the_baselines():
    table = build_model_table(make_listings())
    assert table.shape == (60, 12)
    assert "room_type_Private room" in table
    assert "room_type_Entire home/apt" not in table
    assert "neighbourhood_group_Bronx" not in table


def test_incomplete_rows_are_dropped():
    df = make_listings()
    df.loc[0, "reviews_per_month"] = None
    assert len(build_model_table(df)) == 59


def test_regression_metrics_by_hand():
    # Errors are 1, 0 and -2, and the total variation around the mean of 2 is 2.
    score = score_regression([1, 2, 3], [0, 2, 5])
    assert score.mae == pytest.approx(1.0)
    assert score.mse == pytest.approx(5 / 3)
    assert score.r2 == pytest.approx(1 - 5 / 2)


def test_predicting_the_mean_scores_zero_r2():
    assert score_regression([1, 2, 3], [2, 2, 2]).r2 == pytest.approx(0.0)


def test_r2_is_refused_for_constant_targets():
    with pytest.raises(ValueError, match="undefined"):
        score_regression([5, 5], [5, 4])


def test_classification_metrics_by_hand():
    score = score_classification([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
    assert (score.tn, score.fp, score.fn, score.tp) == (1, 1, 1, 2)
    assert score.accuracy == pytest.approx(3 / 5)
    assert score.precision == score.recall == score.f1 == pytest.approx(2 / 3)


def test_no_positive_predictions_gives_zero_not_an_error():
    score = score_classification([1, 0], [0, 0])
    assert (score.precision, score.recall, score.f1) == (0.0, 0.0, 0.0)


def test_empty_predictions_are_refused():
    with pytest.raises(ValueError, match="empty"):
        score_classification([], [])


def test_a_price_equal_to_the_median_is_affordable():
    assert expensive_labels(pd.Series([99, 100, 101]), 100).tolist() == [0, 0, 1]


def test_best_threshold_separates_the_classes():
    threshold, f1 = best_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.7, 0.9]))
    assert 0.3 < threshold <= 0.7
    assert f1 == 1.0


def test_kmeans_finds_two_obvious_groups():
    points = scale_table(pd.DataFrame({"a": [0, 1, 0, 50, 51, 50], "b": [0, 0, 1, 50, 50, 51]}))
    clusters = fit_clusters(points, k=2)
    assert len(set(clusters[:3])) == len(set(clusters[3:])) == 1
    assert clusters[0] != clusters[3]


def test_more_clusters_lower_the_inertia():
    scaled = scale_table(build_model_table(make_listings()))
    inertias = [score.inertia for score in score_k_values(scaled, range(2, 5))]
    assert inertias == sorted(inertias, reverse=True)


def test_missing_file_has_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Cleaned listings file not found"):
        load_listings(tmp_path / "nothing.csv")


def test_missing_column_is_named(tmp_path):
    path = tmp_path / "bad.csv"
    make_listings().drop(columns="room_type").to_csv(path, index=False)
    with pytest.raises(ValueError, match="room_type"):
        load_listings(path)
