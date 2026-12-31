"""Retrain on the real data and compare with the numbers printed in the lab report.

The random forest is trained with 10 trees here to keep CI fast. The full 100-tree
result comes from `python src/main.py`.
"""

import json
from pathlib import Path

import pytest
from sklearn.metrics import f1_score, r2_score

from classification import best_threshold, fit_logistic, knn_accuracy
from clustering import fit_clusters, scale_table
from data import build_model_table, load_listings, split_inputs_target
from main import main
from regression import fit_all, fit_random_forest, split_prices

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def table():
    return build_model_table(load_listings(ROOT / "data" / "NYC_Airbnb_Cleaned.csv.gz"))


@pytest.fixture(scope="module")
def split(table):
    return split_prices(*split_inputs_target(table))


@pytest.fixture(scope="module")
def models(split):
    return fit_all(split, include_forest=False)


@pytest.fixture(scope="module")
def logistic(table):
    return fit_logistic(table)


def test_data_and_split_sizes(table, split):
    assert table.shape == (44331, 12)
    assert (len(split.X_train), len(split.X_test)) == (35464, 8867)


@pytest.mark.parametrize(
    ("name", "mae", "rmse", "r2"),
    [
        ("Simple Linear", 49.18, 59.46, 0.0005),
        ("Multiple Linear", 32.10, 42.18, 0.4971),
        ("Polynomial (deg 2)", 31.94, 42.03, 0.5006),
        ("Decision Tree", 30.99, 41.24, 0.5193),
    ],
)
def test_regression_scores_match_the_report(models, name, mae, rmse, r2):
    score = models[name].score
    assert score.mae == pytest.approx(mae, abs=0.01)
    assert score.rmse == pytest.approx(rmse, abs=0.01)
    assert score.r2 == pytest.approx(r2, abs=0.001)


def test_handwritten_r2_matches_sklearn(models, split):
    tree = models["Decision Tree"]
    assert tree.score.r2 == pytest.approx(r2_score(split.y_test, tree.predictions))


def test_small_forest_already_beats_the_single_tree(models, split):
    forest = fit_random_forest(split, n_estimators=10)
    assert forest.score.mae < models["Decision Tree"].score.mae


def test_logistic_regression_matches_the_report(logistic):
    score = logistic.score
    assert score.accuracy == pytest.approx(0.8117, abs=0.002)
    assert score.f1 == pytest.approx(0.7987, abs=0.002)
    assert logistic.auc == pytest.approx(0.876, abs=0.002)
    assert score.tn + score.fp + score.fn + score.tp == 8867
    predictions = (logistic.probabilities > 0.5).astype(int)
    assert score.f1 == pytest.approx(f1_score(logistic.y_test, predictions))


def test_best_threshold_matches_the_report(logistic):
    threshold, f1 = best_threshold(logistic.y_test, logistic.probabilities)
    assert threshold == pytest.approx(0.41, abs=0.02)
    assert f1 == pytest.approx(0.8008, abs=0.002)
    assert f1 > logistic.score.f1


def test_knn_matches_the_report(table):
    scores = knn_accuracy(table, k_values=(1, 5))
    assert scores[1] == pytest.approx(0.7483, abs=0.003)
    assert scores[5] == pytest.approx(0.8010, abs=0.003)


def test_cluster_sizes_match_the_report(table):
    clusters = fit_clusters(scale_table(table))
    sizes = sorted(int((clusters == cluster).sum()) for cluster in set(clusters))
    assert sizes == pytest.approx([358, 5503, 18483, 19987], rel=0.01)


def test_saved_metrics_hold_the_full_forest_result():
    saved = json.loads((ROOT / "assets" / "metrics.json").read_text(encoding="utf-8"))
    forest = saved["regression"]["Random Forest"]
    assert forest["mae"] == pytest.approx(30.20, abs=0.01)
    assert forest["r2"] == pytest.approx(0.538, abs=0.001)


def test_quick_cli_run(capsys):
    assert main(["--quick"]) == 0
    printed = capsys.readouterr().out
    assert "Decision Tree" in printed
    assert "Random Forest" not in printed


def test_lab_only_run_stops_before_the_improved_version(monkeypatch):
    calls = []
    monkeypatch.setattr("main.run_lab", lambda df, quick, assets: calls.append("lab") or {})
    monkeypatch.setattr("main.run_improved", lambda df, assets: calls.append("improved") or {})
    assert main(["--lab"]) == 0
    assert calls == ["lab"]
    assert main([]) == 0
    assert calls == ["lab", "lab", "improved"]


def test_cli_reports_a_missing_file(tmp_path, capsys):
    assert main(["--data", str(tmp_path / "none.csv")]) == 1
    assert "not found" in capsys.readouterr().err
