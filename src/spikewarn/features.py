"""Feature panel keyed on data month t (the latest month the forecaster has).

Own-series features use months <= t. Neighbour, country and FX features use month
t-1, because other markets' month-t rows may not be on HDX yet when a live
forecast is made. Missing months are never filled: a feature that needs a
missing month is NaN (XGBoost handles NaN natively).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from spikewarn.labels import ELIGIBLE, SPIKE

NEIGHBOUR_KM = 250.0
CATEGORY_CODES = {
    "cereals and tubers": 0, "pulses and nuts": 1, "vegetables and fruits": 2,
    "meat, fish and eggs": 3, "milk and dairy": 4, "oil and fats": 5, "miscellaneous food": 6,
}
FEATURES = [
    "alps_0", "alps_chg_1", "alps_chg_2", "alps_chg_3",
    "logp_chg_1", "logp_chg_3", "logp_chg_6", "months_since_alert",
    "nbr_alps_mean", "nbr_alps_max", "country_stress_share",
    "fx_chg_1", "fx_chg_3", "month_of_year", "category_code",
]
_STRESS_OR_WORSE = {"stress", "alert", "crisis"}


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(h))


def _at(keys: pd.DataFrame, src: pd.DataFrame, on: list[str], col: str, months_back: int) -> np.ndarray:
    """Value of ``col`` in ``src`` at (same ``on`` keys, month - months_back); NaN if absent."""
    shifted = src[[*on, "month", col]].copy()
    shifted["month"] = shifted["month"] + pd.DateOffset(months=months_back)
    return keys[[*on, "month"]].merge(shifted, on=[*on, "month"], how="left")[col].to_numpy()


def _neighbours(al: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Mean/max ALPS of same-commodity, same-price-type series within 250 km, as of month t-1."""
    out = []
    for _, g in meta.groupby(["commodity_id", "pricetype"]):
        g = g.dropna(subset=["latitude", "longitude"])
        if len(g) < 2:
            continue
        lat, lon, mkt = g["latitude"].to_numpy(), g["longitude"].to_numpy(), g["market_id"].to_numpy()
        dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        adj = (dist <= NEIGHBOUR_KM) & (mkt[:, None] != mkt[None, :])
        if not adj.any():
            continue
        wide = al[al["series_id"].isin(g["series_id"])].pivot(index="month", columns="series_id", values="alps")
        wide = wide.reindex(columns=g["series_id"])
        vals = wide.to_numpy()
        present = ~np.isnan(vals)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.nan_to_num(vals) @ adj.T / (present.astype(float) @ adj.T)
        mx = np.full_like(vals, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for j in range(adj.shape[0]):
                if adj[j].any():
                    mx[:, j] = np.nanmax(vals[:, adj[j]], axis=1)
        months = wide.index + pd.DateOffset(months=1)          # value at t-1 serves month t
        n_months, n_series = vals.shape
        out.append(pd.DataFrame({
            "series_id": np.tile(wide.columns.to_numpy(), n_months),
            "month": np.repeat(months.to_numpy(), n_series),
            "nbr_alps_mean": mean.ravel(),
            "nbr_alps_max": mx.ravel(),
        }))
    if not out:
        return pd.DataFrame({
            "series_id": pd.Series(dtype=al["series_id"].dtype),
            "month": pd.Series(dtype="datetime64[ns]"),
            "nbr_alps_mean": pd.Series(dtype="float64"),
            "nbr_alps_max": pd.Series(dtype="float64"),
        })
    return pd.concat(out, ignore_index=True)       # each series is in exactly one group


def build_features(panel: pd.DataFrame, alps_df: pd.DataFrame) -> pd.DataFrame:
    meta = panel.drop_duplicates("series_id")[
        ["series_id", "countryiso3", "market", "market_id", "commodity", "commodity_id",
         "pricetype", "category", "currency", "latitude", "longitude"]]
    al = alps_df.merge(panel[["series_id", "month", "price", "usdprice"]], on=["series_id", "month"], how="left")
    al = al.merge(meta, on="series_id", how="left").sort_values(["series_id", "month"]).reset_index(drop=True)
    on = ["series_id"]

    f = al[["series_id", "month", "countryiso3", "band", "market", "commodity", "pricetype",
            "latitude", "longitude"]].copy()
    f["alps_0"] = al["alps"].to_numpy()
    for k in (1, 2, 3):
        f[f"alps_chg_{k}"] = f["alps_0"] - _at(f, al, on, "alps", k)
    al["logp"] = np.log(al["price"])
    for k in (1, 3, 6):
        f[f"logp_chg_{k}"] = al["logp"].to_numpy() - _at(f, al, on, "logp", k)

    idx = al["month"].dt.year * 12 + al["month"].dt.month
    last_spike = idx.where(al["band"].isin(SPIKE)).groupby(al["series_id"]).ffill()
    f["months_since_alert"] = (idx - last_spike).to_numpy()

    nbr = _neighbours(al, meta)
    f = f.merge(nbr, on=["series_id", "month"], how="left")

    banded = al[al["band"].notna()]
    share = (banded.assign(bad=banded["band"].isin(_STRESS_OR_WORSE))
             .groupby(["countryiso3", "month"], as_index=False)["bad"].mean()
             .rename(columns={"bad": "country_stress_share"}))
    f["country_stress_share"] = _at(f, share, ["countryiso3"], "country_stress_share", 1)

    fx_rows = al[(al["usdprice"] > 0) & (al["currency"] != "USD")]
    fx = (fx_rows.assign(fx=np.log(fx_rows["price"] / fx_rows["usdprice"]))
          .groupby(["countryiso3", "month"], as_index=False)["fx"].median())
    fx_prev = _at(f, fx, ["countryiso3"], "fx", 1)          # as of t-1
    for k in (1, 3):
        f[f"fx_chg_{k}"] = fx_prev - _at(f, fx, ["countryiso3"], "fx", 1 + k)

    f["month_of_year"] = f["month"].dt.month
    f["category_code"] = al["category"].map(CATEGORY_CODES).fillna(-1).astype(int).to_numpy()
    f = f[f["band"].isin(ELIGIBLE)].reset_index(drop=True)
    return f[[c for c in f.columns if c not in FEATURES] + FEATURES]
