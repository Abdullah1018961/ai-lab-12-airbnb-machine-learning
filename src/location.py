"""Improved version, step 1: use latitude, longitude and neighbourhood as inputs.

The lab models know only the borough. Here the same seven features are joined with the exact
position and the neighbourhood name, and everything that has to be learned from the data
sits inside a pipeline, so it is learned from training rows only.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from data import COORDINATES, NEIGHBOURHOOD

RARE = 50  # neighbourhoods with fewer training listings than this share one column


def add_location(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Join latitude, longitude and the neighbourhood name (still text) to the lab inputs."""
    location = df.loc[X.index, [*COORDINATES, NEIGHBOURHOOD]]
    if location.isna().any(axis=None):
        raise ValueError("Some listings have no latitude, longitude or neighbourhood")
    return X.join(location)


def neighbourhood_encoder() -> OneHotEncoder:
    """One 0/1 column per common neighbourhood.

    Rare neighbourhoods, and names never seen in training, go into one shared column.
    Prices are not used here, so the encoding cannot leak the target.
    """
    return OneHotEncoder(
        min_frequency=RARE, handle_unknown="infrequent_if_exist", sparse_output=False
    )


def with_location(*steps: BaseEstimator) -> Pipeline:
    """Put the neighbourhood encoding in front of a model (and of its scaler, if any)."""
    columns = ColumnTransformer(
        [("neighbourhood", neighbourhood_encoder(), [NEIGHBOURHOOD])], remainder="passthrough"
    )
    return make_pipeline(columns, *steps)
