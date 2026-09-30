"""Fetch WFP food prices from HDX and clean them into a monthly series panel.

Source: HDX dataset ``global-wfp-food-prices`` (keyless CKAN API), one CSV per
calendar year named ``Global WFP food prices {YYYY}``. Resource URLs are resolved
through ``package_show`` on every run and are never hardcoded. The older
``wfp-food-prices`` slug is frozen at 2021-08; do not use it.

License: CC BY-IGO. Data: World Food Programme, via the Humanitarian Data Exchange.
"""
from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path

import pandas as pd
import requests

CKAN_URL = "https://data.humdata.org/api/3/action/package_show"
DATASET_ID = "global-wfp-food-prices"
EARLIEST_YEAR = 1990
_YEAR_RE = re.compile(r"^Global WFP food prices (\d{4})$")

REQUIRED_COLUMNS = (
    "date", "countryiso3", "market", "market_id", "latitude", "longitude",
    "category", "commodity", "commodity_id", "unit", "priceflag", "pricetype",
    "currency", "price", "usdprice",
)
SERIES_KEY = ["market_id", "commodity_id", "pricetype", "unit", "currency"]
_META = ["countryiso3", "market", "latitude", "longitude", "category", "commodity", *SERIES_KEY]


class SchemaError(ValueError):
    """The HDX data no longer has the shape this code depends on."""


def parse_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (series, month): food only, measured prices preferred over aggregates."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise SchemaError(f"HDX CSV is missing columns: {missing}")
    df = raw.loc[:, list(REQUIRED_COLUMNS)].copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")  # the HXL tag row becomes NaT
    for col in ("latitude", "longitude", "price", "usdprice", "market_id", "commodity_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "price", "market_id", "commodity_id"])
    df = df[(df["category"] != "non-food") & (df["price"] > 0)].copy()
    flags = df["priceflag"].fillna("").astype(str).str.split(",")
    df = df[~flags.apply(lambda f: "forecast" in f)]
    df["is_actual"] = flags.loc[df.index].apply(lambda f: "actual" in f)
    df[["market_id", "commodity_id"]] = df[["market_id", "commodity_id"]].astype("int64")
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["series_id"] = df[SERIES_KEY[0]].astype(str)
    for col in SERIES_KEY[1:]:
        df["series_id"] = df["series_id"] + "|" + df[col].astype(str)
    has_actual = df.groupby(["series_id", "month"])["is_actual"].transform("any")
    df = df[df["is_actual"] | ~has_actual]
    out = df.groupby(["series_id", "month"], as_index=False).agg(
        price=("price", "mean"),
        usdprice=("usdprice", "mean"),
        **{c: (c, "first") for c in _META},
    )
    return out.sort_values(["series_id", "month"]).reset_index(drop=True)


def _get(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(1, 4):
        try:
            r = session.get(url, params=params, timeout=180)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(15 * attempt)
    raise AssertionError("unreachable")


def resolve_year_urls(session: requests.Session | None = None) -> dict[int, str]:
    r = _get(session or requests.Session(), CKAN_URL, params={"id": DATASET_ID})
    out = {}
    for res in r.json()["result"]["resources"]:
        m = _YEAR_RE.match(res.get("name", ""))
        if m and int(m.group(1)) >= EARLIEST_YEAR:
            out[int(m.group(1))] = res["url"]
    if not out:
        raise SchemaError("HDX package lists no per-year resources")
    return out


def load_panel(cache_dir: Path, refresh_years: set[int] | None = None,
               session: requests.Session | None = None) -> pd.DataFrame:
    """Download missing (or ``refresh_years``) year files into ``cache_dir``, then parse all.

    Years in ``refresh_years`` that HDX does not list yet (early January) are skipped.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    frames = []
    for year, url in sorted(resolve_year_urls(session).items()):
        path = cache_dir / f"wfp_{year}.csv"
        if not path.exists() or year in (refresh_years or set()):
            path.write_bytes(_get(session, url).content)
        frames.append(pd.read_csv(path, low_memory=False))
    return parse_raw(pd.concat(frames, ignore_index=True))


def measure_lag_months(latest_month: pd.Timestamp, today: dt.date) -> int:
    """Whole months from the latest data month to today, at least 1."""
    return max(1, (today.year * 12 + today.month) - (latest_month.year * 12 + latest_month.month))
