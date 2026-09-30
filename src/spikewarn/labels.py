"""New-spike labels: a series in normal/stress at month t that reaches alert/crisis in t+1..t+3.

Series already in alert/crisis at t are not scored; predicting that they stay
there is trivial and would inflate results. A row is unlabelled (NaN) until its
3-month window has closed, or if none of the window's months has an ALPS band.

A window is closed when t+3 <= the cutoff month. The cutoff is either one Timestamp
for every series, or a Series indexed by series_id giving each series its own cutoff
(pipeline.build_dataset passes the latest month of the series' country, so countries
that publish late are not labelled from partial windows). Series missing from that
Series stay unlabelled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ELIGIBLE = {"normal", "stress"}
SPIKE = {"alert", "crisis"}
HORIZON = 3


def new_spike_labels(alps_df: pd.DataFrame, last_month: pd.Timestamp | pd.Series) -> pd.DataFrame:
    key = alps_df.set_index(["series_id", "month"])["band"]
    is_spike = key.isin(SPIKE)
    has_band = key.notna()
    rows = alps_df.loc[alps_df["band"].isin(ELIGIBLE), ["series_id", "month"]].reset_index(drop=True)
    any_spike = np.zeros(len(rows), dtype=bool)
    any_band = np.zeros(len(rows), dtype=bool)
    for k in range(1, HORIZON + 1):
        future = pd.MultiIndex.from_arrays([rows["series_id"], rows["month"] + pd.DateOffset(months=k)])
        any_spike |= is_spike.reindex(future, fill_value=False).to_numpy(dtype=bool)
        any_band |= has_band.reindex(future, fill_value=False).to_numpy(dtype=bool)
    label = np.where(any_spike, 1.0, np.where(any_band, 0.0, np.nan))
    cutoff = rows["series_id"].map(last_month) if isinstance(last_month, pd.Series) else last_month
    closed = (rows["month"] + pd.DateOffset(months=HORIZON)) <= cutoff   # NaT cutoff -> False
    rows["label"] = np.where(closed.to_numpy(), label, np.nan)
    return rows
