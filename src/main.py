"""Command line entry point: run the lab, then the improved version, and print the scores."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from classification import best_threshold, fit_logistic, knn_accuracy
from clustering import (
    agreement,
    choose_k,
    drop_borough,
    fit_clusters,
    project_2d,
    scale_table,
    score_k_values,
    summarise_clusters,
)
from data import build_model_table, load_listings, split_inputs_target
from improved import (
    compare_on_test,
    cross_validate_new_hosts,
    cross_validate_prices,
    tune_classifiers,
)
from location import add_location
from regression import fit_all, split_prices
from validation import cross_validate_models

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define and read the command line options."""
    parser = argparse.ArgumentParser(description="Train the NYC Airbnb models from the lab.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "NYC_Airbnb_Cleaned.csv.gz")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="lab models only, without the random forest, clustering and cross-validation",
    )
    parser.add_argument("--lab", action="store_true", help="run only the lab as submitted")
    parser.add_argument(
        "--save", action="store_true", help="redraw assets/*.png and rewrite assets/metrics.json"
    )
    args = parser.parse_args(argv)
    if args.save and (args.quick or args.lab):
        parser.error("--save needs the full run, so it cannot be used with --quick or --lab")
    return args


def run_lab(df: pd.DataFrame, quick: bool = False, assets: Path | None = None) -> dict[str, object]:
    """Train the eight lab models, print the results and return them as plain numbers."""
    table = build_model_table(df)
    X, y = split_inputs_target(table)
    split = split_prices(X, y)
    print(f"Listings: {len(table):,} | inputs: {X.shape[1]}")
    print(f"Train: {len(split.X_train):,} | test: {len(split.X_test):,}")

    print("\nRegression (test set, best first)")
    models = fit_all(split, include_forest=not quick)
    for name, fitted in sorted(models.items(), key=lambda item: item[1].score.mae):
        s = fitted.score
        print(f"  {name:<20} MAE={s.mae:.2f}  RMSE={s.rmse:.2f}  R2={s.r2:.4f}")

    print(f"\nClassification (Expensive = price above ${y.median():g})")
    logistic = fit_logistic(table)
    s = logistic.score
    print(f"  Logistic   accuracy={s.accuracy:.4f}  precision={s.precision:.4f}  "
          f"recall={s.recall:.4f}  F1={s.f1:.4f}  AUC={logistic.auc:.4f}")
    print(f"             TN={s.tn} FP={s.fp} FN={s.fn} TP={s.tp}")
    threshold, threshold_f1 = best_threshold(logistic.y_test, logistic.probabilities)
    print(f"             best threshold={threshold:.2f}  F1={threshold_f1:.4f}")
    knn = knn_accuracy(table)
    print("  KNN        " + "  ".join(f"k={k}: {value:.4f}" for k, value in knn.items()))

    results: dict[str, object] = {
        "rows": len(table),
        "regression": {name: asdict(fitted.score) for name, fitted in models.items()},
        "logistic": asdict(s) | {"auc": logistic.auc},
        "threshold": {"value": threshold, "f1": threshold_f1},
        "knn_accuracy": knn,
    }
    if quick:
        return results

    print("\nK-Means")
    scaled = scale_table(table)
    k_scores = score_k_values(scaled)
    for score in k_scores:
        print(f"  k={score.k}  inertia={score.inertia:,.0f}  silhouette={score.silhouette:.3f}")
    clusters = fit_clusters(scaled)
    summary = summarise_clusters(table, clusters, df["neighbourhood_group"])
    print(summary.to_string())

    print("\n5-fold cross-validation")
    folds = cross_validate_models(table)
    print(folds.round(4).to_string(index=False))

    results["k_scores"] = [asdict(score) for score in k_scores]
    results["clusters"] = summary.reset_index().to_dict(orient="records")
    results["cross_validation"] = folds.to_dict(orient="records")

    if assets is not None:
        import plots

        assets.mkdir(parents=True, exist_ok=True)
        points, kept = project_2d(scaled)
        results["pca_variance_kept"] = kept
        plots.plot_regression(models, split.y_test, assets / "regression_comparison.png")
        plots.plot_importance(
            models["Random Forest"].model, X.columns, assets / "feature_importance.png"
        )
        plots.plot_classification(logistic, knn, assets / "classification.png")
        plots.plot_k_choice(k_scores, assets / "choosing_k.png")
        plots.plot_clusters(points, clusters, summary, kept, assets / "clusters_pca.png")
    return results


def run_improved(df: pd.DataFrame, assets: Path | None = None) -> dict[str, object]:
    """Location features, gradient boosting, a validated threshold, clusters without borough."""
    table = build_model_table(df)
    lab_inputs, y = split_inputs_target(table)
    columns = list(lab_inputs.columns)
    X = add_location(lab_inputs, df)

    print("\n=== Improved version ===")
    print("\nPrice models on the lab's test set")
    prices = compare_on_test(X, y, columns)
    for r in prices:
        print(f"  {r.model:<18} {r.features:<14} MAE={r.score.mae:.2f}  "
              f"RMSE={r.score.rmse:.2f}  R2={r.score.r2:.4f}")

    print("\n5-fold cross-validation (same folds as the lab)")
    folds = cross_validate_prices(X, y, columns)
    print(folds.drop(columns="r2_folds").round(4).to_string(index=False))
    print("\n5-fold cross-validation with unseen hosts")
    host_folds = cross_validate_new_hosts(X, y, columns, df.loc[X.index, "host_id"])
    print(host_folds.drop(columns="r2_folds").round(4).to_string(index=False))

    print("\nThreshold chosen on validation rows, scored on test rows")
    tuned = tune_classifiers(X, y, columns)
    for r in tuned:
        print(f"  {r.name:<24} F1 at 0.50={r.at_default.f1:.4f}  "
              f"F1 at {r.threshold:.2f}={r.at_tuned.f1:.4f}  accuracy "
              f"{r.at_default.accuracy:.4f} -> {r.at_tuned.accuracy:.4f}")

    print("\nK-Means without borough")
    boroughs, rooms = (df.loc[table.index, c] for c in ("neighbourhood_group", "room_type"))
    small_table = drop_borough(table)
    scaled = scale_table(small_table)
    k_scores = score_k_values(scaled, range(2, 11))
    for score in k_scores:
        print(f"  k={score.k:<2}  silhouette={score.silhouette:.3f}  smallest={score.smallest}")
    k = choose_k(k_scores, len(table))
    before = fit_clusters(scale_table(table))
    after = fit_clusters(scaled, k)
    no_price = fit_clusters(scale_table(small_table.drop(columns="price")), k)
    summary = summarise_clusters(table, after, df["neighbourhood_group"])
    print(f"  chosen k={k}\n{summary.to_string()}")
    rand_index = {
        "borough_before": agreement(before, boroughs),
        "borough_after": agreement(after, boroughs),
        "room_type_before": agreement(before, rooms),
        "room_type_after": agreement(after, rooms),
        "after_with_and_without_price": agreement(after, no_price),
    }
    print("  adjusted Rand index: "
          + ", ".join(f"{name}={value:.3f}" for name, value in rand_index.items()))

    if assets is not None:
        import plots_improved

        actual = split_prices(X, y).y_test
        plots_improved.plot_location(folds, prices, actual, X, assets / "improved_location.png")
        plots_improved.plot_threshold(tuned, assets / "improved_threshold.png")
        plots_improved.plot_borough_effect(
            k_scores, k, before, after, df.loc[table.index], assets / "improved_clusters.png"
        )
    return {
        "test_set": [
            {"model": r.model, "features": r.features} | asdict(r.score) for r in prices
        ],
        "cross_validation": folds.to_dict(orient="records"),
        "cross_validation_unseen_hosts": host_folds.to_dict(orient="records"),
        "threshold": [
            {
                "name": r.name,
                "threshold": r.threshold,
                "validation_f1": r.validation_f1,
                "test_at_0.50": asdict(r.at_default),
                "test_at_tuned": asdict(r.at_tuned),
            }
            for r in tuned
        ],
        "k_scores": [asdict(score) for score in k_scores],
        "k": k,
        "clusters": summary.reset_index().to_dict(orient="records"),
        "adjusted_rand_index": rand_index,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the lab and return a process exit code."""
    args = parse_args(argv)
    try:
        df = load_listings(args.data)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    assets = ROOT / "assets" if args.save else None
    results = run_lab(df, quick=args.quick, assets=assets)
    if not (args.quick or args.lab):
        results["improved"] = run_improved(df, assets)
    if assets is not None:
        text = json.dumps(results, indent=2, default=float)
        (assets / "metrics.json").write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved figures and metrics.json in {assets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
