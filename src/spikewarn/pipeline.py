"""Glue: panel + ALPS → (features, labels) → training rows."""
from __future__ import annotations

import pandas as pd

from spikewarn.features import build_features
from spikewarn.labels import new_spike_labels


def build_dataset(panel: pd.DataFrame, alps_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats = build_features(panel, alps_df)
    labs = new_spike_labels(alps_df, panel["month"].max())
    return feats, labs


def training_rows(feats: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame:
    rows = feats.merge(labs.dropna(subset=["label"]), on=["series_id", "month"], how="inner")
    rows["label"] = rows["label"].astype(int)
    return rows
