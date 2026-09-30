"""Point-in-time ALPS (WFP Alert for Price Spikes).

    ALPS_t = (p_t - p_hat_t) / sigma

p_hat_t comes from an OLS fit of
    p = a + b * trend + sum_{m=2..12} c_m * 1[calendar month == m]
on the series' observations strictly before t, and sigma is that fit's residual
standard deviation (ddof = 13 parameters).

Source status: this form follows secondary descriptions of WFP's technical note
(April 2014): ALPS compares the price with its seasonal-trend estimate, scaled by
the historic residual SD. The note itself refused automated access on 2026-09-29,
so the exact form is UNCONFIRMED against the primary source. If the note is
obtained, reconcile and re-run.

Point-in-time: the fit for month t never sees t or later, so appending future
months cannot change past values (tests/test_alps.py::test_hindsight_invariance).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = ("normal", "stress", "alert", "crisis")
MIN_OBS_IN_36 = 30
N_PARAMS = 13


def band(values: pd.Series) -> pd.Series:
    out = pd.Series([None] * len(values), index=values.index, dtype="object")
    out[values < 0.25] = "normal"
    out[(values >= 0.25) & (values < 1)] = "stress"
    out[(values >= 1) & (values < 2)] = "alert"
    out[values >= 2] = "crisis"
    return out


def alps_for_series(months: pd.Series, prices: pd.Series) -> np.ndarray:
    """ALPS per observation of one series. ``months`` must be sorted, unique month starts.

    Requires that prices are finite and positive (fetch.parse_raw guarantees this).
    """
    months = pd.Series(pd.to_datetime(months)).reset_index(drop=True)
    t = (months.dt.year * 12 + months.dt.month).to_numpy()
    p = np.asarray(prices, dtype=float)

    if not np.all(np.isfinite(p)):
        raise ValueError("prices must be finite")

    out = np.full(len(t), np.nan)
    if len(t) == 0:
        return out
    moy = months.dt.month.to_numpy()
    X = np.column_stack([np.ones(len(t)), t - t[0], *[(moy == m).astype(float) for m in range(2, 13)]])
    for i in range(len(t)):
        in_window = (t >= t[i] - 36) & (t < t[i])
        if in_window.sum() < MIN_OBS_IN_36:
            continue

        # Skip if target month never appears in prior observations (rank-deficient design)
        if moy[i] not in moy[:i]:
            continue

        Xh, ph = X[:i], p[:i]
        coef, _, rank, _ = np.linalg.lstsq(Xh, ph, rcond=None)
        dof = len(ph) - rank
        if dof <= 0:
            continue
        resid = ph - Xh @ coef
        sigma = np.sqrt(resid @ resid / dof)
        if not np.isfinite(sigma) or sigma <= 1e-9 * max(1.0, np.abs(ph).mean()):
            continue
        out[i] = (p[i] - X[i] @ coef) / sigma
    return out


def compute_alps(panel: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sid, g in panel.sort_values(["series_id", "month"]).groupby("series_id", sort=False):
        parts.append(pd.DataFrame({
            "series_id": sid,
            "month": g["month"].to_numpy(),
            "alps": alps_for_series(g["month"], g["price"]),
        }))
    out = pd.concat(parts, ignore_index=True)
    out["band"] = band(out["alps"])
    return out
