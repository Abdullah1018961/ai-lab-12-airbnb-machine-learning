"""Command line entry point: train every model from the lab and print the scores."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from classification import best_threshold, fit_logistic, knn_accuracy
from clustering import fit_clusters, project_2d, scale_table, score_k_values, summarise_clusters
from data import build_model_table, load_listings, split_inputs_target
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
        help="skip the random forest, clustering and cross-validation",
    )
    parser.add_argument(
        "--save", action="store_true", help="redraw assets/*.png and rewrite assets/metrics.json"
    )
    args = parser.parse_args(argv)
    if args.quick and args.save:
        parser.error("--save needs the full run, so it cannot be used with --quick")
    return args


def run(df: pd.DataFrame, quick: bool = False, assets: Path | None = None) -> dict[str, object]:
    """Train the models, print the results and return them as plain numbers."""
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
        text = json.dumps(results, indent=2, default=float)
        (assets / "metrics.json").write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved figures and metrics.json in {assets}")
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the lab and return a process exit code."""
    args = parse_args(argv)
    try:
        df = load_listings(args.data)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    run(df, quick=args.quick, assets=ROOT / "assets" if args.save else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
