"""Load the cleaned listings and turn them into model inputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

NUMERIC = [
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]
CATEGORICAL = ["room_type", "neighbourhood_group"]
COORDINATES = ["latitude", "longitude"]  # used by the improved version only
NEIGHBOURHOOD = "neighbourhood"
TARGET = "price"


def load_listings(path: str | Path) -> pd.DataFrame:
    """Read the cleaned CSV (plain or gzipped) and check the columns the models need."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned listings file not found: {path}")
    df = pd.read_csv(path)
    needed = [*CATEGORICAL, *NUMERIC, *COORDINATES, NEIGHBOURHOOD, TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return df


def build_model_table(df: pd.DataFrame) -> pd.DataFrame:
    """Keep seven features plus price and one-hot encode the two text columns.

    drop_first=True removes one column per category, so "Entire home/apt" and "Bronx"
    become the baselines that the linear coefficients are compared with.
    """
    data = df[CATEGORICAL + NUMERIC + [TARGET]].dropna()
    return pd.get_dummies(data, columns=CATEGORICAL, drop_first=True, dtype=int)


def split_inputs_target(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the inputs X from the target y (price)."""
    return table.drop(columns=TARGET), table[TARGET]
