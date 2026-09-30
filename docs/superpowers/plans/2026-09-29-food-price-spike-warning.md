# Food Price Spike Early Warning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public repo that predicts which WFP food markets will move into a *new* ALPS price spike (alert/crisis) within 3 months, beats or honestly fails to beat a rule baseline, lets you watch training live, and publishes weekly scored predictions with a self-grading scorecard.

**Architecture:** A `src/spikewarn` package runs as a pipeline of pure pandas functions: fetch (HDX) → point-in-time ALPS → new-spike labels → features → XGBoost model with baselines. Training writes an atomically replaced `progress.json` that a local Chart.js page polls every second. A weekly GitHub Actions job scores the latest month with the frozen model, upserts a prediction log on a public HF dataset, resolves 3-month-old outcomes, and deploys a static Leaflet page to GitHub Pages.

**Tech Stack:** Python 3.11, pandas, numpy, requests, xgboost ≥ 2.0, scikit-learn, huggingface_hub ≥ 0.24, pyarrow, pytest; Chart.js 4.4.4 and Leaflet 1.9.4 from CDN; GitHub Actions + Pages.

**Spec:** `docs/superpowers/specs/2026-09-29-food-price-spike-warning-design.md`

## Global Constraints

- Python ≥ 3.11. Locally, always use `.venv/Scripts/python` (created in Task 1 from `C:/ProgramData/anaconda3/python.exe`). Bare `python` on this machine is a Microsoft Store stub.
- ALPS bands: normal < 0.25, stress 0.25–1, alert 1–2, crisis ≥ 2.
- New-spike label: band at data month t ∈ {normal, stress} → 1 if alert/crisis in any of t+1…t+3.
- ALPS at t is fit only on data before t; it needs ≥ 30 of the prior 36 months observed.
- Neighbour and country features use month t−1; neighbour radius is 250 km, same commodity and price type.
- Split by t: train ≤ 2019-12, validation 2020-01…2021-12, test ≥ 2022-01. The test set is scored once.
- Bootstrap: 1,000 resamples over country × calendar-year blocks, paired across scorers, 95% CI.
- Raw HDX data is never committed; `data/` and `runs/` are gitignored.
- The live dashboard shows train/validation metrics only until status is `done`.
- Always pass `encoding="utf-8"` to text writes (the Windows default is cp1252).
- Attribution: "Data: World Food Programme, via the Humanitarian Data Exchange (CC BY-IGO)".
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Hyperinflation series** (Sudan, Venezuela, Zimbabwe): prices grow exponentially, so a linear-trend fit sees huge residuals. ALPS must stay finite and never crash (Task 2 test).
2. **Flat price series** (the same administered price for years): σ = 0 → ALPS must be NaN, not ±inf (Task 2 test).
3. **Markets with missing lat/lon:** they get no neighbours (NaN features); they must not be treated as within 250 km of everything (Task 5 test).
4. **Early January:** the new year's HDX resource may not exist yet, while `refresh_years` asks for it. Fetch must skip it quietly (Task 1 test).
5. **Market names containing `</script>`, quotes or `&`** in the public page's embedded JSON must not break the page (Task 10 test).

---

### Task 1: Scaffold and HDX fetch

**Files:**
- Create: `pyproject.toml`, `.gitignore` (overwrite), `src/spikewarn/__init__.py`, `src/spikewarn/fetch.py`
- Test: `tests/test_fetch.py`

**Interfaces:**
- Produces:
  - `fetch.SERIES_KEY: list[str]`, `fetch.REQUIRED_COLUMNS: tuple[str, ...]`, `class fetch.SchemaError(ValueError)`
  - `fetch.parse_raw(raw: pd.DataFrame) -> pd.DataFrame` with columns `series_id, month, price, usdprice, countryiso3, market, latitude, longitude, category, commodity, market_id, commodity_id, pricetype, unit, currency`; one row per (series_id, month); `month` is a month-start Timestamp
  - `fetch.resolve_year_urls(session: requests.Session | None = None) -> dict[int, str]`
  - `fetch.load_panel(cache_dir: Path, refresh_years: set[int] | None = None, session: requests.Session | None = None) -> pd.DataFrame`
  - `fetch.measure_lag_months(latest_month: pd.Timestamp, today: datetime.date) -> int`

- [ ] **Step 1: Create the scaffold and venv**

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "spikewarn"
version = "0.1.0"
description = "Early warning for new food price spikes in WFP-monitored markets"
requires-python = ">=3.11"
license = {text = "MIT"}
dependencies = [
  "pandas>=2.1",
  "numpy>=1.24",
  "requests>=2.31",
  "pyarrow>=14",
  "xgboost>=2.0",
  "scikit-learn>=1.3",
  "huggingface_hub>=0.24",
]

[project.optional-dependencies]
dev = ["pytest>=7.4"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
spikewarn = ["dashboard/*.html", "site_template.html"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`.gitignore`:
```
data/
runs/
_site/
.venv/
__pycache__/
*.pyc
*.egg-info/
.env
```

`src/spikewarn/__init__.py`:
```python
"""Early warning for new food price spikes in WFP-monitored markets."""
```

Run:
```bash
cd C:/Users/zande/PycharmProjects/food-price-spike-warning
C:/ProgramData/anaconda3/python.exe -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```
Expected: installs without error.

- [ ] **Step 2: Write the failing tests**

`tests/test_fetch.py`:
```python
import datetime as dt
import io

import pandas as pd
import pytest

from spikewarn import fetch

HEADER = ("date,admin1,admin2,market,market_id,latitude,longitude,category,commodity,"
          "commodity_id,unit,priceflag,pricetype,currency,price,usdprice,countryiso3\n")
HXL = ("#date,#adm1+name,#adm2+name,#loc+market+name,#loc+market+code,#geo+lat,#geo+lon,"
       "#item+type,#item+name,#item+code,#item+unit,#item+price+flag,#item+price+type,"
       "#currency,#value,#value+usd,#country+code\n")
ROWS = """\
2020-01-15,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,actual,Retail,XOF,100,0.17,MLI
2020-01-15,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,aggregate,Retail,XOF,300,0.50,MLI
2020-02-01,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,actual,Retail,XOF,110,0.18,MLI
2020-02-15,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,actual,Retail,XOF,130,0.21,MLI
2020-03-15,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,aggregate,Retail,XOF,120,0.20,MLI
2020-04-15,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,forecast,Retail,XOF,999,1.60,MLI
2020-01-15,A,B,M1,1,10.0,20.0,non-food,Fuel (diesel),99,L,actual,Retail,XOF,500,0.80,MLI
2020-01-15,A,B,M1,1,10.0,20.0,cereals and tubers,Maize,51,KG,actual,Wholesale,XOF,80,0.13,MLI
"""


def raw() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(HEADER + HXL + ROWS), low_memory=False)


def retail(df):
    return df[df["pricetype"] == "Retail"].set_index("month")["price"]


def test_prefers_actual_and_averages_within_month():
    p = retail(fetch.parse_raw(raw()))
    assert p[pd.Timestamp("2020-01-01")] == 100      # aggregate 300 dropped
    assert p[pd.Timestamp("2020-02-01")] == 120      # mean of 110 and 130
    assert p[pd.Timestamp("2020-03-01")] == 120      # aggregate kept when no actual


def test_drops_forecast_nonfood_and_hxl_rows():
    df = fetch.parse_raw(raw())
    assert pd.Timestamp("2020-04-01") not in set(df["month"])
    assert 99 not in set(df["commodity_id"])
    assert len(df) == 4


def test_wholesale_is_a_separate_series():
    df = fetch.parse_raw(raw())
    assert df["series_id"].nunique() == 2
    assert df["series_id"].str.count(r"\|").eq(4).all()


def test_missing_column_raises():
    with pytest.raises(fetch.SchemaError, match="usdprice"):
        fetch.parse_raw(raw().drop(columns=["usdprice"]))


def test_load_panel_caches_and_refreshes(tmp_path, monkeypatch):
    calls = []
    body = (HEADER + HXL + ROWS).encode()

    class Resp:
        content = body

    monkeypatch.setattr(fetch, "resolve_year_urls", lambda session=None: {2020: "u2020"})
    monkeypatch.setattr(fetch, "_get", lambda session, url, params=None: calls.append(url) or Resp())
    fetch.load_panel(tmp_path)
    fetch.load_panel(tmp_path)
    assert calls == ["u2020"]                        # second run served from cache
    fetch.load_panel(tmp_path, refresh_years={2020, 2027})  # 2027 not published yet
    assert calls == ["u2020", "u2020"]


def test_measure_lag_months():
    assert fetch.measure_lag_months(pd.Timestamp("2026-08-01"), dt.date(2026, 9, 29)) == 1
    assert fetch.measure_lag_months(pd.Timestamp("2026-09-01"), dt.date(2026, 9, 29)) == 1
    assert fetch.measure_lag_months(pd.Timestamp("2026-05-01"), dt.date(2026, 9, 2)) == 4
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_fetch.py -v`
Expected: FAIL with `ImportError: cannot import name 'fetch'`

- [ ] **Step 4: Implement `fetch.py`**

`src/spikewarn/fetch.py`:
```python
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
    df["date"] = pd.to_datetime(df["date"], errors="coerce")  # the HXL tag row becomes NaT
    for col in ("latitude", "longitude", "price", "usdprice", "market_id", "commodity_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "price", "market_id", "commodity_id"])
    df = df[(df["category"] != "non-food") & (df["price"] > 0)]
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
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_fetch.py -v`
Expected: 6 passed

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore src tests
git commit -m "Add package scaffold and HDX fetch with cleaning rules

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Point-in-time ALPS

**Files:**
- Create: `src/spikewarn/alps.py`
- Test: `tests/test_alps.py`

**Interfaces:**
- Consumes: a panel from `fetch.parse_raw` (columns `series_id, month, price`)
- Produces:
  - `alps.BANDS = ("normal", "stress", "alert", "crisis")`
  - `alps.band(values: pd.Series) -> pd.Series` (object dtype; NaN → None)
  - `alps.alps_for_series(months: pd.Series, prices: pd.Series) -> np.ndarray`
  - `alps.compute_alps(panel: pd.DataFrame) -> pd.DataFrame` with columns `series_id, month, alps, band`

- [ ] **Step 1: Write the failing tests**

`tests/test_alps.py`:
```python
import numpy as np
import pandas as pd

from spikewarn import alps


def months(n, start="2010-01-01"):
    return pd.Series(pd.date_range(start, periods=n, freq="MS"))


def seasonal(n, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    return pd.Series(100 + 0.5 * k + 10 * np.sin(2 * np.pi * k / 12) + rng.normal(0, 1, n))


def test_band_thresholds():
    b = alps.band(pd.Series([-1, 0.24, 0.25, 0.99, 1.0, 1.99, 2.0, np.nan]))
    assert list(b) == ["normal", "normal", "stress", "stress", "alert", "alert", "crisis", None]


def test_seasonal_series_is_normal_and_spike_is_crisis():
    p = seasonal(60)
    p[50] += 15
    a = alps.alps_for_series(months(60), p)
    assert np.isnan(a[:30]).all()
    assert a[50] > 2
    assert np.nanmedian(np.abs(np.delete(a[36:], 50 - 36))) < 1.5


def test_needs_30_of_prior_36_months():
    m = months(60).drop(index=range(20, 30)).reset_index(drop=True)   # 10-month gap
    p = seasonal(60).drop(index=range(20, 30)).reset_index(drop=True)
    a = alps.alps_for_series(m, p)
    # month 40 (index 30 after drop) sees only 26 of its prior 36 months
    assert np.isnan(a[30])


def test_hindsight_invariance():
    p = seasonal(72, seed=3)
    short = alps.alps_for_series(months(60), p[:60])
    long = alps.alps_for_series(months(72), p)
    np.testing.assert_array_equal(short, long[:60])


def test_flat_series_gives_nan_not_inf():
    a = alps.alps_for_series(months(48), pd.Series(np.full(48, 50.0)))
    assert not np.isinf(a).any()
    assert np.isnan(a).all()


def test_hyperinflation_stays_finite():
    p = pd.Series(10 * 1.08 ** np.arange(72))
    a = alps.alps_for_series(months(72), p)
    assert np.isfinite(a[36:]).all()


def test_compute_alps_frame():
    panel = pd.DataFrame({"series_id": "s1", "month": months(48), "price": seasonal(48)})
    out = alps.compute_alps(panel)
    assert list(out.columns) == ["series_id", "month", "alps", "band"]
    assert len(out) == 48
    assert out["band"].iloc[40] in alps.BANDS
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_alps.py -v`
Expected: FAIL with `ImportError: cannot import name 'alps'`

- [ ] **Step 3: Implement `alps.py`**

`src/spikewarn/alps.py`:
```python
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
    """ALPS per observation of one series. ``months`` must be sorted, unique month starts."""
    months = pd.Series(pd.to_datetime(months)).reset_index(drop=True)
    t = (months.dt.year * 12 + months.dt.month).to_numpy()
    p = np.asarray(prices, dtype=float)
    out = np.full(len(t), np.nan)
    if len(t) == 0:
        return out
    moy = months.dt.month.to_numpy()
    X = np.column_stack([np.ones(len(t)), t - t[0], *[(moy == m).astype(float) for m in range(2, 13)]])
    for i in range(len(t)):
        in_window = (t >= t[i] - 36) & (t < t[i])
        if in_window.sum() < MIN_OBS_IN_36:
            continue
        Xh, ph = X[:i], p[:i]
        dof = len(ph) - N_PARAMS
        if dof <= 0:
            continue
        coef, *_ = np.linalg.lstsq(Xh, ph, rcond=None)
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_alps.py -v`
Expected: 7 passed. If `test_seasonal_series_is_normal_and_spike_is_crisis` fails on the median bound, print `a[36:]` and check the regression before loosening anything: a correct fit on this synthetic series has residual SD ≈ 1.

- [ ] **Step 5: Commit**

```bash
git add src/spikewarn/alps.py tests/test_alps.py
git commit -m "Add point-in-time ALPS with hindsight-invariance test

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: New-spike labels

**Files:**
- Create: `src/spikewarn/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `alps.compute_alps` output (`series_id, month, alps, band`)
- Produces:
  - `labels.ELIGIBLE = {"normal", "stress"}`, `labels.SPIKE = {"alert", "crisis"}`, `labels.HORIZON = 3`
  - `labels.new_spike_labels(alps_df: pd.DataFrame, last_month: pd.Timestamp) -> pd.DataFrame` with columns `series_id, month, label` (float: 1.0 / 0.0 / NaN); rows are eligible series-months only

- [ ] **Step 1: Write the failing tests**

`tests/test_labels.py`:
```python
import numpy as np
import pandas as pd

from spikewarn import labels


def frame(bands, sid="s", start="2020-01-01"):
    m = pd.date_range(start, periods=len(bands), freq="MS")
    return pd.DataFrame({"series_id": sid, "month": m, "alps": 0.0, "band": bands})


def lab(df, last=None):
    last = last if last is not None else df["month"].max()
    return labels.new_spike_labels(df, last).set_index("month")["label"]


def test_normal_then_alert_within_three_months_is_positive():
    s = lab(frame(["normal", "normal", "alert", "normal", "normal", "normal"]))
    assert s[pd.Timestamp("2020-01-01")] == 1.0


def test_stress_staying_stress_is_negative():
    s = lab(frame(["stress"] * 6))
    assert s[pd.Timestamp("2020-01-01")] == 0.0


def test_already_in_alert_is_not_scored():
    s = lab(frame(["alert", "normal", "normal", "normal", "normal"]))
    assert pd.Timestamp("2020-01-01") not in s.index


def test_spike_after_horizon_is_negative():
    s = lab(frame(["normal", "normal", "normal", "normal", "crisis"]))
    assert s[pd.Timestamp("2020-01-01")] == 0.0


def test_open_window_is_unlabelled():
    s = lab(frame(["normal", "alert", "normal"]))
    assert np.isnan(s[pd.Timestamp("2020-01-01")])   # t+3 is after the last month


def test_no_observed_future_is_unlabelled():
    df = frame(["normal", None, None, None, "normal"])
    s = lab(df)
    assert np.isnan(s[pd.Timestamp("2020-01-01")])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_labels.py -v`
Expected: FAIL with `ImportError: cannot import name 'labels'`

- [ ] **Step 3: Implement `labels.py`**

`src/spikewarn/labels.py`:
```python
"""New-spike labels: a series in normal/stress at month t that reaches alert/crisis in t+1..t+3.

Series already in alert/crisis at t are not scored; predicting that they stay
there is trivial and would inflate results. A row is unlabelled (NaN) until its
3-month window has closed, or if none of the window's months has an ALPS band.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ELIGIBLE = {"normal", "stress"}
SPIKE = {"alert", "crisis"}
HORIZON = 3


def new_spike_labels(alps_df: pd.DataFrame, last_month: pd.Timestamp) -> pd.DataFrame:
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
    closed = (rows["month"] + pd.DateOffset(months=HORIZON)) <= last_month
    rows["label"] = np.where(closed.to_numpy(), label, np.nan)
    return rows
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_labels.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/spikewarn/labels.py tests/test_labels.py
git commit -m "Add new-spike labels with closed-window rule

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Real-data checkpoint — base rate and publication lag

This runs on real HDX data (about 200 MB into the gitignored `data/hdx/`). **Stop after this task and show the user the numbers:** the spec sets the success goal only after the base rate is known.

**Files:**
- Create: `scripts/measure.py`, `docs/measurements.md` (generated, committed)

**Interfaces:**
- Consumes: `fetch.load_panel`, `fetch.measure_lag_months`, `alps.compute_alps`, `labels.new_spike_labels`
- Produces: `data/alps.parquet` (a cache reused by Task 8's `--reuse-alps`), `docs/measurements.md`

- [ ] **Step 1: Write the script**

`scripts/measure.py`:
```python
"""Measure new-spike base rates and HDX publication lag before any modelling.

    .venv/Scripts/python scripts/measure.py
"""
import datetime as dt
from pathlib import Path

import pandas as pd

from spikewarn import alps, fetch, labels

today = dt.date.today()
panel = fetch.load_panel(Path("data/hdx"), refresh_years={today.year, today.year - 1})
latest = panel["month"].max()
lag = fetch.measure_lag_months(latest, today)
a = alps.compute_alps(panel)
a.to_parquet("data/alps.parquet")
lab = labels.new_spike_labels(a, latest).dropna(subset=["label"])
lab["split"] = pd.cut(lab["month"], [pd.Timestamp("1900-01-01"), pd.Timestamp("2019-12-01"),
                                      pd.Timestamp("2021-12-01"), pd.Timestamp("2100-01-01")],
                      labels=["train", "valid", "test"])
by_split = lab.groupby("split", observed=True)["label"].agg(rows="size", positives="sum", base_rate="mean")
by_year = lab.groupby(lab["month"].dt.year)["label"].agg(rows="size", positives="sum", base_rate="mean")
bands = a["band"].value_counts(dropna=False)

lines = [
    f"# Measurements ({today.isoformat()})", "",
    f"- Panel: {len(panel):,} series-months, {panel['series_id'].nunique():,} series, "
    f"{panel['countryiso3'].nunique()} countries, data through {latest:%Y-%m}",
    f"- Publication lag: {lag} month(s)",
    f"- ALPS computable: {a['alps'].notna().mean():.1%} of series-months", "",
    "## Band counts", "", bands.to_markdown(), "",
    "## New-spike labels by split", "", by_split.to_markdown(floatfmt=".4f"), "",
    "## By year", "", by_year.to_markdown(floatfmt=".4f"), "",
]
Path("docs/measurements.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
```

- [ ] **Step 2: Run it**

Run: `.venv/Scripts/python -m pip install tabulate && .venv/Scripts/python -u scripts/measure.py`
Expected: prints the report. The ALPS step can take several minutes; the `-u` flag keeps output unbuffered. Sanity checks:
- ALPS computable for a large share (> 40%) of series-months
- alert+crisis together are a minority of bands
- the test split has at least a few hundred positives

If any check fails, stop and investigate before continuing.

- [ ] **Step 3: Add `tabulate` to dev dependencies**

In `pyproject.toml`, change `dev = ["pytest>=7.4"]` to `dev = ["pytest>=7.4", "tabulate>=0.9"]`.

- [ ] **Step 4: Commit, then STOP for the user**

```bash
git add scripts/measure.py docs/measurements.md pyproject.toml
git commit -m "Measure new-spike base rates and HDX publication lag

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Show the user `docs/measurements.md`, propose a success goal against the rule baseline, and wait for agreement before Task 5.

---

### Task 5: Features

**Files:**
- Create: `src/spikewarn/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `fetch.parse_raw` panel; `alps.compute_alps` output; `labels.ELIGIBLE`, `labels.SPIKE`
- Produces:
  - `features.FEATURES: list[str]` (15 names, fixed order)
  - `features.CATEGORY_CODES: dict[str, int]`
  - `features.haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray`
  - `features.build_features(panel: pd.DataFrame, alps_df: pd.DataFrame) -> pd.DataFrame` with columns `series_id, month, countryiso3, band, market, commodity, pricetype, latitude, longitude, *FEATURES`; rows are eligible (normal/stress) series-months only

- [ ] **Step 1: Write the failing tests**

`tests/test_features.py`:
```python
import numpy as np
import pandas as pd

from spikewarn import features

M = pd.date_range("2020-01-01", periods=6, freq="MS")


def make(markets):
    """markets: list of (market_id, lat, lon, commodity_id, alps_values)."""
    panel, al = [], []
    for mid, lat, lon, cid, vals in markets:
        sid = f"{mid}|{cid}|Retail|KG|XOF"
        for i, v in enumerate(vals):
            panel.append(dict(series_id=sid, month=M[i], price=100.0 + i, usdprice=0.2 + 0.01 * i,
                              countryiso3="MLI", market=f"M{mid}", latitude=lat, longitude=lon,
                              category="cereals and tubers", commodity="Maize", market_id=mid,
                              commodity_id=cid, pricetype="Retail", unit="KG", currency="XOF"))
            al.append(dict(series_id=sid, month=M[i], alps=v))
    al = pd.DataFrame(al)
    from spikewarn.alps import band
    al["band"] = band(al["alps"])
    return pd.DataFrame(panel), al


def row(f, mid, month, cid=51):
    sid = f"{mid}|{cid}|Retail|KG|XOF"
    return f[(f["series_id"] == sid) & (f["month"] == month)].iloc[0]


def test_haversine_one_degree_at_equator():
    assert abs(features.haversine_km(0.0, 0.0, 0.0, 1.0) - 111.19) < 0.1


def test_own_changes_use_calendar_months():
    panel, al = make([(1, 10, 20, 51, [0.1, 0.2, 0.3, 0.1, 0.2, 0.1])])
    f = features.build_features(panel, al)
    r = row(f, 1, M[3])
    assert np.isclose(r["alps_chg_1"], 0.1 - 0.3)
    assert np.isclose(r["alps_chg_3"], 0.1 - 0.1)


def test_missing_prior_month_gives_nan():
    panel, al = make([(1, 10, 20, 51, [0.1, 0.2, 0.3, 0.1, 0.2, 0.1])])
    keep = al["month"] != M[2]
    f = features.build_features(panel[panel["month"] != M[2]], al[keep])
    assert np.isnan(row(f, 1, M[3])["alps_chg_1"])


def test_neighbours_use_previous_month_radius_and_commodity():
    panel, al = make([
        (1, 10.0, 20.0, 51, [0.0] * 6),
        (2, 10.0, 20.9, 51, [0.0, 0.0, 1.5, 9.0, 0.0, 0.0]),   # ~98 km away
        (3, 10.0, 24.0, 51, [5.0] * 6),                        # ~438 km away
        (4, 10.0, 20.1, 77, [7.0] * 6),                        # other commodity
    ])
    r = row(features.build_features(panel, al), 1, M[3])
    assert r["nbr_alps_mean"] == 1.5 and r["nbr_alps_max"] == 1.5


def test_missing_coordinates_have_no_neighbours():
    panel, al = make([(1, np.nan, np.nan, 51, [0.0] * 6), (2, 10.0, 20.0, 51, [1.5] * 6)])
    r = row(features.build_features(panel, al), 1, M[3])
    assert np.isnan(r["nbr_alps_mean"])


def test_country_share_uses_previous_month():
    panel, al = make([(1, 10, 20, 51, [0.0] * 6), (2, 30, 40, 51, [0.0, 0.0, 0.5, 0.0, 0.0, 0.0])])
    r = row(features.build_features(panel, al), 1, M[3])
    assert r["country_stress_share"] == 0.5


def test_future_rows_do_not_change_past_features():
    panel, al = make([(1, 10, 20, 51, [0.1, 0.2, 0.3, 0.1, 0.2, 0.1]),
                      (2, 10, 20.5, 51, [0.0, 0.3, 0.2, 0.1, 0.0, 0.1])])
    base = features.build_features(panel, al)
    al2, panel2 = al.copy(), panel.copy()
    al2.loc[al2["month"] > M[3], "alps"] = 1.7
    panel2.loc[panel2["month"] > M[3], ["price", "usdprice"]] = [9999.0, 0.001]
    from spikewarn.alps import band
    al2["band"] = band(al2["alps"])
    moved = features.build_features(panel2, al2)
    cols = features.FEATURES
    a = base[base["month"] <= M[3]].sort_values(["series_id", "month"])[cols].to_numpy()
    b = moved[moved["month"] <= M[3]].sort_values(["series_id", "month"])[cols].to_numpy()
    np.testing.assert_array_equal(a, b)


def test_only_eligible_rows_and_fixed_columns():
    panel, al = make([(1, 10, 20, 51, [0.1, 1.5, 0.3, 2.5, 0.2, 0.1])])
    f = features.build_features(panel, al)
    assert set(f["band"]) <= {"normal", "stress"}
    assert list(f.columns[-len(features.FEATURES):]) == features.FEATURES
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_features.py -v`
Expected: FAIL with `ImportError: cannot import name 'features'`

- [ ] **Step 3: Implement `features.py`**

`src/spikewarn/features.py`:
```python
"""Feature panel keyed on data month t (the latest month the forecaster has).

Own-series features use months <= t. Neighbour and country features use month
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
        return pd.DataFrame(columns=["series_id", "month", "nbr_alps_mean", "nbr_alps_max"])
    return pd.concat(out, ignore_index=True)       # each series is in exactly one group


def build_features(panel: pd.DataFrame, alps_df: pd.DataFrame) -> pd.DataFrame:
    meta = panel.drop_duplicates("series_id")[
        ["series_id", "countryiso3", "market", "market_id", "commodity", "commodity_id",
         "pricetype", "category", "latitude", "longitude"]]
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

    fx_rows = al[al["usdprice"] > 0]
    fx = (fx_rows.assign(fx=np.log(fx_rows["price"] / fx_rows["usdprice"]))
          .groupby(["countryiso3", "month"], as_index=False)["fx"].median())
    fx_now = _at(f, fx, ["countryiso3"], "fx", 0)
    for k in (1, 3):
        f[f"fx_chg_{k}"] = fx_now - _at(f, fx, ["countryiso3"], "fx", k)

    f["month_of_year"] = f["month"].dt.month
    f["category_code"] = al["category"].map(CATEGORY_CODES).fillna(-1).astype(int).to_numpy()
    f = f[f["band"].isin(ELIGIBLE)].reset_index(drop=True)
    return f[[c for c in f.columns if c not in FEATURES] + FEATURES]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_features.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/spikewarn/features.py tests/test_features.py
git commit -m "Add feature panel with t-1 neighbour and country features

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Run state and XGBoost live callback (dashboard backend)

**Files:**
- Create: `src/spikewarn/progress.py`
- Test: `tests/test_progress.py`

**Interfaces:**
- Produces:
  - `class progress.Progress(run_dir: Path, config: dict)` with attribute `state: dict` (keys: `status, started, updated, config, data, baselines, trials, current, importance, calibration, test, log`), and methods `log(msg: str) -> None`, `save(throttle: bool = False) -> None`, `set(**fields) -> None`. Writes `run_dir/progress.json` atomically and `run_dir.parent/latest.txt`.
  - `class progress.LiveCallback(xgboost.callback.TrainingCallback)`, `LiveCallback(progress: Progress)`. Appends `{"round", "train_logloss", "valid_logloss", "valid_ap"}` to `progress.state["current"]["curve"]` and keeps `current["best_round"]` and `current["best_ap"]` up to date. Expects `eval_set=[train, valid]` and `eval_metric=["logloss", "aucpr"]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_progress.py`:
```python
import json

import numpy as np
from xgboost import XGBClassifier

from spikewarn.progress import LiveCallback, Progress


def test_progress_writes_json_and_latest_pointer(tmp_path):
    p = Progress(tmp_path / "run1", {"a": 1})
    p.set(status="training")
    state = json.loads((tmp_path / "run1" / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "training" and state["config"] == {"a": 1}
    assert state["test"] is None
    assert (tmp_path / "latest.txt").read_text(encoding="utf-8").strip() == "run1"


def test_log_is_capped(tmp_path):
    p = Progress(tmp_path / "r", {})
    for i in range(350):
        p.log(f"line {i}")
    assert len(p.state["log"]) == 300 and p.state["log"][-1].endswith("line 349")


def test_throttle_skips_rapid_writes(tmp_path):
    p = Progress(tmp_path / "r", {})
    p.save()
    p.state["status"] = "changed"
    p.save(throttle=True)
    on_disk = json.loads((tmp_path / "r" / "progress.json").read_text(encoding="utf-8"))
    assert on_disk["status"] != "changed"


def test_live_callback_records_every_round(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.normal(0, 0.5, 400) > 1).astype(int)
    p = Progress(tmp_path / "r", {})
    p.state["current"] = {"trial": 0, "params": {}, "curve": []}
    clf = XGBClassifier(n_estimators=15, max_depth=2, eval_metric=["logloss", "aucpr"],
                        callbacks=[LiveCallback(p)])
    clf.fit(X[:300], y[:300], eval_set=[(X[:300], y[:300]), (X[300:], y[300:])], verbose=False)
    curve = p.state["current"]["curve"]
    assert [r["round"] for r in curve] == list(range(15))
    assert set(curve[0]) == {"round", "train_logloss", "valid_logloss", "valid_ap"}
    assert p.state["current"]["best_ap"] == max(r["valid_ap"] for r in curve)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_progress.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'spikewarn.progress'`

- [ ] **Step 3: Implement `progress.py`**

`src/spikewarn/progress.py`:
```python
"""Training run state as JSON, polled by the live dashboard.

The file is replaced atomically (write .tmp, then os.replace) so the page never
reads half a file. ``save(throttle=True)`` writes at most every 0.5 s. Same
pattern as ShippingDataPipeline's src/ml/*/train.py.
"""
from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from xgboost.callback import TrainingCallback


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Progress:
    def __init__(self, run_dir: Path, config: dict) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "progress.json"
        self._last = 0.0
        self.state: dict[str, Any] = {
            "status": "starting", "started": _now(), "updated": None,
            "config": config, "data": {}, "baselines": {}, "trials": [],
            "current": None, "importance": [], "calibration": None, "test": None, "log": [],
        }
        (run_dir.parent / "latest.txt").write_text(run_dir.name, encoding="utf-8")
        self.save()

    def log(self, msg: str) -> None:
        stamp = datetime.now(UTC).strftime("%H:%M:%S")
        print(f"[{stamp}] {msg}", flush=True)
        self.state["log"] = [*self.state["log"], f"{stamp} {msg}"][-300:]
        self.save()

    def set(self, **fields: Any) -> None:
        self.state.update(fields)
        self.save()

    def save(self, throttle: bool = False) -> None:
        if throttle and time.monotonic() - self._last < 0.5:
            return
        self._last = time.monotonic()
        self.state["updated"] = _now()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, default=str), encoding="utf-8")
        os.replace(tmp, self.path)


class LiveCallback(TrainingCallback):
    """Push per-round train/validation metrics into ``progress.state['current']``."""

    def __init__(self, progress: Progress) -> None:
        super().__init__()
        self.progress = progress

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        train, valid = evals_log["validation_0"], evals_log["validation_1"]
        cur = self.progress.state["current"]
        point = {
            "round": epoch,
            "train_logloss": float(train["logloss"][-1]),
            "valid_logloss": float(valid["logloss"][-1]),
            "valid_ap": float(valid["aucpr"][-1]),
        }
        cur["curve"].append(point)
        if point["valid_ap"] > cur.get("best_ap", float("-inf")):
            cur["best_ap"], cur["best_round"] = point["valid_ap"], epoch
        self.progress.save(throttle=True)
        return False
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_progress.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/spikewarn/progress.py tests/test_progress.py
git commit -m "Add run-state JSON and XGBoost live callback for the dashboard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Live training dashboard page and server

**Files:**
- Create: `src/spikewarn/dashboard/__init__.py` (empty), `src/spikewarn/dashboard/live.html`, `src/spikewarn/dashboard/serve.py`
- Test: `tests/test_dashboard.py`

**Interfaces:**
- Consumes: the `progress.json` schema from Task 6
- Produces:
  - `dashboard.serve.serve(runs_dir: Path, port: int = 8765) -> ThreadingHTTPServer` (runs in a daemon thread; copies `live.html` to `runs_dir/index.html`)
  - CLI replay: `.venv/Scripts/python -m spikewarn.dashboard.serve runs`

- [ ] **Step 1: Write the failing test**

`tests/test_dashboard.py`:
```python
import json
import urllib.request

from spikewarn.dashboard.serve import serve
from spikewarn.progress import Progress


def test_server_serves_page_pointer_and_progress(tmp_path):
    Progress(tmp_path / "run7", {"x": 1})
    httpd = serve(tmp_path, port=0)
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        page = urllib.request.urlopen(f"{base}/index.html").read().decode("utf-8")
        assert "Training monitor" in page and "chart.js@4.4.4" in page
        assert urllib.request.urlopen(f"{base}/latest.txt").read().decode().strip() == "run7"
        resp = urllib.request.urlopen(f"{base}/run7/progress.json")
        assert resp.headers["Cache-Control"] == "no-store"
        assert json.loads(resp.read())["config"] == {"x": 1}
    finally:
        httpd.shutdown()


def test_page_hides_test_results_until_done():
    from pathlib import Path
    import spikewarn.dashboard as d
    html = (Path(d.__file__).parent / "live.html").read_text(encoding="utf-8")
    assert 's.status === "done" && s.test' in html
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/Scripts/python -m pytest tests/test_dashboard.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'spikewarn.dashboard'`

- [ ] **Step 3: Implement the server**

`src/spikewarn/dashboard/__init__.py`: empty file.

`src/spikewarn/dashboard/serve.py`:
```python
"""Serve runs/ with the live training page at http://localhost:8765/.

    .venv/Scripts/python -m spikewarn.dashboard.serve runs    # replay or watch a run
"""
from __future__ import annotations

import functools
import shutil
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _NoCache(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:  # keep the training console readable
        pass


def serve(runs_dir: Path, port: int = 8765) -> ThreadingHTTPServer:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("live.html"), runs_dir / "index.html")
    handler = functools.partial(_NoCache, directory=str(runs_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


if __name__ == "__main__":
    server = serve(Path(sys.argv[1] if len(sys.argv) > 1 else "runs"))
    print(f"Dashboard: http://localhost:{server.server_address[1]}/  (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()
```

- [ ] **Step 4: Write the page**

`src/spikewarn/dashboard/live.html`:
```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Training monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
:root { --bg:#fff; --fg:#1a1a1a; --muted:#666; --card:#f4f4f6; --line:#ddd;
        --train:#8a8a8a; --valid:#2563eb; --rule:#d97706; --logreg:#7c3aed; --best:#16a34a; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#111; --fg:#eee; --muted:#9a9a9a; --card:#1c1c1f; --line:#333;
          --train:#9ca3af; --valid:#60a5fa; --rule:#fbbf24; --logreg:#a78bfa; --best:#4ade80; }
}
body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
h1 { font-size:18px; margin:0 0 4px; }
h2 { font-size:13px; margin:0 0 8px; color:var(--muted); font-weight:600; }
.grid { display:grid; gap:12px; margin-top:12px; grid-template-columns:repeat(auto-fit, minmax(340px, 1fr)); }
.card { background:var(--card); border-radius:8px; padding:12px; min-width:0; }
.chart { position:relative; height:240px; }
table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
th, td { padding:4px 6px; border-bottom:1px solid var(--line); text-align:right; }
th:first-child, td:first-child { text-align:left; }
tr.best td { color:var(--best); font-weight:600; }
#log { font:12px ui-monospace, monospace; white-space:pre-wrap; max-height:200px; overflow:auto; color:var(--muted); }
.muted { color:var(--muted); }
.hidden { display:none; }
</style>
</head>
<body>
<h1>Training monitor <span id="run" class="muted"></span></h1>
<div id="status" class="muted">Waiting for progress.json…</div>
<div class="grid">
  <div class="card"><h2>Data</h2><table id="data"></table></div>
  <div class="card"><h2>Validation average precision per round (current trial)</h2><div class="chart"><canvas id="ap"></canvas></div></div>
  <div class="card"><h2>Log-loss per round (current trial)</h2><div class="chart"><canvas id="loss"></canvas></div></div>
  <div class="card"><h2>Hyperparameter trials</h2><table id="trials"></table></div>
  <div class="card"><h2>Feature importance, best trial (share of gain)</h2><div class="chart"><canvas id="imp"></canvas></div></div>
  <div class="card"><h2>Calibration on validation</h2><div class="chart"><canvas id="cal"></canvas></div></div>
  <div class="card hidden" id="testcard"><h2>Test set: scored once, after training</h2><table id="test"></table></div>
  <div class="card"><h2>Log</h2><div id="log"></div></div>
</div>
<script>
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt = (x, d = 3) => (x == null || Number.isNaN(x)) ? "–" : Number(x).toFixed(d);
const ci = (m) => `${fmt(m.value)} <span class="muted">[${fmt(m.lo)}, ${fmt(m.hi)}]</span>`;
let runId = new URLSearchParams(location.search).get("run");

const base = { animation:false, responsive:true, maintainAspectRatio:false };
const lineChart = (id, y) => new Chart(document.getElementById(id), { type:"line", data:{ labels:[], datasets:[] },
  options:{ ...base, interaction:{ mode:"index", intersect:false }, elements:{ point:{ radius:0 } },
    scales:{ x:{ title:{ display:true, text:"boosting round" } }, y:{ title:{ display:true, text:y } } } } });
const apChart = lineChart("ap", "average precision");
const lossChart = lineChart("loss", "log-loss");
const impChart = new Chart(document.getElementById("imp"), { type:"bar", data:{ labels:[], datasets:[] },
  options:{ ...base, indexAxis:"y", plugins:{ legend:{ display:false } } } });
const calChart = new Chart(document.getElementById("cal"), { type:"scatter", data:{ datasets:[] },
  options:{ ...base, scales:{ x:{ min:0, max:1, title:{ display:true, text:"predicted risk" } },
                              y:{ min:0, max:1, title:{ display:true, text:"observed rate" } } } } });

function curves(s) {
  const cur = s.current || s.trials[s.trials.length - 1];
  if (!cur || !cur.curve || !cur.curve.length) return;
  const c = cur.curve, n = c.length, labels = c.map((r) => r.round);
  const flat = (v) => Array(n).fill(v);
  const ds = [{ label:"validation AP", data:c.map((r) => r.valid_ap), borderColor:css("--valid") }];
  ds.push({ label:`best round ${cur.best_round}`, data:c.map((r) => r.round === cur.best_round ? r.valid_ap : null),
            borderColor:css("--best"), backgroundColor:css("--best"), pointRadius:5, showLine:false });
  if (s.baselines.rule_valid_ap != null)
    ds.push({ label:"rule (validation)", data:flat(s.baselines.rule_valid_ap), borderColor:css("--rule"), borderDash:[6, 4] });
  if (s.baselines.logistic_valid_ap != null)
    ds.push({ label:"logistic (validation)", data:flat(s.baselines.logistic_valid_ap), borderColor:css("--logreg"), borderDash:[2, 3] });
  apChart.data = { labels, datasets:ds }; apChart.update();
  lossChart.data = { labels, datasets:[
    { label:"train", data:c.map((r) => r.train_logloss), borderColor:css("--train") },
    { label:"validation", data:c.map((r) => r.valid_logloss), borderColor:css("--valid") } ] };
  lossChart.update();
}

function render(s) {
  document.getElementById("run").textContent = runId;
  const secs = Math.round((new Date(s.updated) - new Date(s.started)) / 1000);
  const cur = s.current;
  const live = cur && cur.best_ap != null ? ` · trial ${cur.trial + 1}: best validation AP ${fmt(cur.best_ap)} at round ${cur.best_round}` : "";
  document.getElementById("status").textContent = `${s.status} · ${secs}s elapsed${live} · updated ${new Date(s.updated).toLocaleTimeString()}`;
  document.getElementById("data").innerHTML = Object.entries(s.data)
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(typeof v === "number" && !Number.isInteger(v) ? fmt(v, 4) : v)}</td></tr>`).join("");
  curves(s);
  const bestIdx = s.trials.length ? s.trials.reduce((b, t, i) => t.valid_ap > s.trials[b].valid_ap ? i : b, 0) : -1;
  document.getElementById("trials").innerHTML = "<tr><th>#</th><th>max_depth</th><th>min_child_weight</th><th>best round</th><th>valid AP</th><th>seconds</th></tr>" +
    s.trials.map((t, i) => `<tr class="${i === bestIdx ? "best" : ""}"><td>${i + 1}</td><td>${t.params.max_depth}</td><td>${t.params.min_child_weight}</td><td>${t.best_round}</td><td>${fmt(t.valid_ap)}</td><td>${Math.round(t.seconds)}</td></tr>`).join("");
  impChart.data = { labels:s.importance.map((r) => r.feature),
                    datasets:[{ data:s.importance.map((r) => r.share), backgroundColor:css("--valid") }] };
  impChart.update();
  if (s.calibration) {
    calChart.data = { datasets:[
      { label:"perfect", data:[{ x:0, y:0 }, { x:1, y:1 }], showLine:true, borderColor:css("--train"), borderDash:[4, 4], pointRadius:0 },
      { label:"model", data:s.calibration.map((b) => ({ x:b.pred, y:b.obs })), showLine:true, borderColor:css("--valid"), backgroundColor:css("--valid") } ] };
    calChart.update();
  }
  const card = document.getElementById("testcard");
  if (s.status === "done" && s.test) {
    card.classList.remove("hidden");
    document.getElementById("test").innerHTML = "<tr><th>scorer</th><th>average precision [95% CI]</th><th>top-5% precision [95% CI]</th></tr>" +
      Object.entries(s.test.overall).map(([name, m]) => `<tr><td>${esc(name)}</td><td>${ci(m.ap)}</td><td>${ci(m.top5)}</td></tr>`).join("");
  } else {
    card.classList.add("hidden");
  }
  const log = document.getElementById("log");
  log.textContent = s.log.slice(-60).join("\n");
  log.scrollTop = log.scrollHeight;
  return s.status;
}

async function tick() {
  let status = null;
  try {
    if (!runId) {
      const r = await fetch("latest.txt", { cache:"no-store" });
      if (r.ok) runId = (await r.text()).trim();
    }
    if (runId) {
      const r = await fetch(`${runId}/progress.json`, { cache:"no-store" });
      if (r.ok) status = render(await r.json());
    }
  } catch (e) {
    document.getElementById("status").textContent = `Cannot reach the server: ${e}`;
  }
  setTimeout(tick, status === "done" ? 10000 : 1000);
}
tick();
</script>
</body>
</html>
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_dashboard.py -v`
Expected: 2 passed

- [ ] **Step 6: Commit**

```bash
git add src/spikewarn/dashboard tests/test_dashboard.py
git commit -m "Add live training dashboard page and local server

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Model training, baselines and evaluation

**Files:**
- Create: `src/spikewarn/pipeline.py`, `src/spikewarn/model.py`, `tests/conftest.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `features.FEATURES`, `features.build_features`, `labels.new_spike_labels`, `alps.compute_alps`, `fetch.load_panel`, `progress.Progress`, `progress.LiveCallback`, `dashboard.serve.serve`
- Produces:
  - `pipeline.build_dataset(panel: pd.DataFrame, alps_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]`, returning `(features_df, labels_df)`. `last_month` is `panel["month"].max()`.
  - `pipeline.training_rows(features_df, labels_df) -> pd.DataFrame` (features merged with non-NaN labels, `label` as int)
  - `model.TRAIN_END`, `model.VALID_END` (Timestamps), `model.GRID: list[dict]`, `model.BASE_PARAMS: dict`
  - `model.split(df) -> dict[str, pd.DataFrame]` with keys `train, valid, test`
  - `model.rule_score(df) -> np.ndarray`
  - `model.average_precision(y, s) -> float`, `model.precision_at_top(y, s, frac=0.05) -> float`
  - `model.bootstrap_ci(groups, y, s, n=1000, seed=7) -> dict` → `{"ap": {"value","lo","hi"}, "top5": {"value","lo","hi"}}`
  - `model.train_and_evaluate(df, progress, grid=GRID, n_boot=1000, base_params=BASE_PARAMS) -> dict` (the report; also sets `report["_model"]` = fitted XGBClassifier and `report["_calibrator"]` = IsotonicRegression)
  - `model.shuffled_label_ap(df, seed=7) -> tuple[float, float]` → (validation AP with shuffled train labels, validation base rate)
  - `model.save_model(model_dir: Path, report: dict, version: str) -> None`. Writes `model.json`, `calibrator.json`, `eval_report.json`, `eval_report.md`.
  - `model.load_model(model_dir: Path) -> tuple[XGBClassifier, Callable[[np.ndarray], np.ndarray], dict]`
  - CLI: `python -m spikewarn.model --cache data/hdx --runs runs --models models [--live] [--port 8765] [--reuse-alps] [--quick]`

- [ ] **Step 1: Write the shared synthetic fixture**

`tests/conftest.py`:
```python
import numpy as np
import pandas as pd
import pytest

from spikewarn.features import FEATURES


def synthetic_rows(n_series=80, start="2012-01-01", end="2024-12-01", seed=0):
    """Feature rows with a learnable label: risk rises with alps_0 and nbr_alps_mean."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="MS")
    n = n_series * len(months)
    df = pd.DataFrame({
        "series_id": np.repeat([f"s{i}" for i in range(n_series)], len(months)),
        "month": np.tile(months, n_series),
        "countryiso3": np.repeat([f"C{i % 8}" for i in range(n_series)], len(months)),
    })
    for f in FEATURES:
        df[f] = rng.normal(size=n)
    df["alps_0"] = rng.uniform(-1, 1, n)
    df["band"] = np.where(df["alps_0"] >= 0.25, "stress", "normal")
    logit = -3.2 + 2.0 * df["alps_0"] + 1.5 * df["nbr_alps_mean"]
    df["label"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def rows():
    return synthetic_rows()
```

- [ ] **Step 2: Write the failing tests**

`tests/test_model.py`:
```python
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from spikewarn import model
from spikewarn.progress import Progress

TINY_GRID = [{"max_depth": 3, "min_child_weight": 1}]
TINY_PARAMS = {**model.BASE_PARAMS, "n_estimators": 60, "early_stopping_rounds": 20}


def test_split_boundaries(rows):
    parts = model.split(rows)
    assert parts["train"]["month"].max() == pd.Timestamp("2019-12-01")
    assert parts["valid"]["month"].min() == pd.Timestamp("2020-01-01")
    assert parts["valid"]["month"].max() == pd.Timestamp("2021-12-01")
    assert parts["test"]["month"].min() == pd.Timestamp("2022-01-01")


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=500) < 0.2).astype(int)
    s = rng.normal(size=500) + y
    assert np.isclose(model.average_precision(y, s), average_precision_score(y, s))


def test_precision_at_top():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0] * 10)
    s = np.arange(100)[::-1].astype(float)   # rows in given order, first ranked highest
    assert model.precision_at_top(y, s, frac=0.1) == 0.2


def test_bootstrap_ci_brackets_point_estimate(rows):
    y = rows["label"].to_numpy()
    s = rows["alps_0"].to_numpy()
    groups = rows["countryiso3"] + rows["month"].dt.strftime("%Y-%m")
    out = model.bootstrap_ci(groups, y, s, n=200)
    for m in ("ap", "top5"):
        assert out[m]["lo"] <= out[m]["value"] <= out[m]["hi"]
        assert out[m]["lo"] < out[m]["hi"]


def test_train_and_evaluate_beats_base_rate_and_hides_test(rows, tmp_path, monkeypatch):
    snapshots = []
    real_save = Progress.save

    def spy(self, throttle=False):
        snapshots.append(copy.deepcopy({"status": self.state["status"], "test": self.state["test"]}))
        return real_save(self, throttle)

    monkeypatch.setattr(Progress, "save", spy)
    p = Progress(tmp_path / "r", {})
    report = model.train_and_evaluate(rows, p, grid=TINY_GRID, n_boot=50, base_params=TINY_PARAMS)
    overall = report["test"]["overall"]
    assert overall["model"]["ap"]["value"] > 2 * overall["base rate"]["ap"]["value"]
    assert set(overall) == {"model", "rule", "logistic", "base rate"}
    assert all(s["test"] is None for s in snapshots if s["status"] != "done")
    assert snapshots[-1]["status"] == "done" and snapshots[-1]["test"] is not None
    assert len(p.state["trials"]) == 1 and p.state["calibration"]


def test_shuffled_labels_score_about_base_rate(rows):
    ap, base = model.shuffled_label_ap(rows)
    assert 0.5 * base < ap < 1.6 * base


def test_save_load_round_trip(rows, tmp_path):
    p = Progress(tmp_path / "r", {})
    report = model.train_and_evaluate(rows, p, grid=TINY_GRID, n_boot=20, base_params=TINY_PARAMS)
    model.save_model(tmp_path / "m", report, version="test-v")
    clf, calibrate, meta = model.load_model(tmp_path / "m")
    X = rows[model.FEATURES].head(50)
    before = report["_calibrator"].predict(report["_model"].predict_proba(X)[:, 1])
    after = calibrate(clf.predict_proba(X)[:, 1])
    np.testing.assert_allclose(before, after, atol=1e-6)
    assert meta["version"] == "test-v" and meta["features"] == model.FEATURES
    assert (tmp_path / "m" / "eval_report.md").read_text(encoding="utf-8").startswith("# Evaluation")
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_model.py -v`
Expected: FAIL with `ImportError: cannot import name 'model'`

- [ ] **Step 4: Implement `pipeline.py`**

`src/spikewarn/pipeline.py`:
```python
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
```

- [ ] **Step 5: Implement `model.py`**

`src/spikewarn/model.py`:
```python
"""Train XGBoost against baselines, calibrate, and score the test set once.

    .venv/Scripts/python -m spikewarn.model --live --reuse-alps
    # dashboard: http://localhost:8765/

The test split (t >= 2022-01) is evaluated exactly once, at the end. The live
dashboard sees only train/validation metrics until status is "done".
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from spikewarn.features import FEATURES
from spikewarn.progress import LiveCallback, Progress

TRAIN_END = pd.Timestamp("2019-12-01")
VALID_END = pd.Timestamp("2021-12-01")
GRID = [{"max_depth": d, "min_child_weight": w} for d in (4, 6) for w in (1, 20)]
BASE_PARAMS = {
    "n_estimators": 2000, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
    "tree_method": "hist", "eval_metric": ["logloss", "aucpr"], "early_stopping_rounds": 100,
    "n_jobs": -1, "random_state": 7,
}


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "train": df[df["month"] <= TRAIN_END],
        "valid": df[(df["month"] > TRAIN_END) & (df["month"] <= VALID_END)],
        "test": df[df["month"] > VALID_END],
    }


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """'In stress and ALPS rising' first; within each group, higher ALPS ranks higher."""
    flag = (df["band"] == "stress") & (df["alps_chg_1"] > 0)
    return flag.to_numpy(float) * 10 + df["alps_0"].fillna(-10).to_numpy()


def _sorted(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.asarray(y, float)[np.argsort(-np.asarray(s, float), kind="stable")]


def _ap_sorted(ys: np.ndarray, w: np.ndarray) -> float:
    tp = np.cumsum(w * ys)
    total = tp[-1]
    if total <= 0:
        return float("nan")
    precision = tp / np.cumsum(w)
    return float(np.sum(precision * w * ys) / total)


def _top_sorted(ys: np.ndarray, w: np.ndarray, frac: float) -> float:
    cw = np.cumsum(w)
    k = max(1, int(np.searchsorted(cw, frac * cw[-1], side="right")))
    return float(np.sum((w * ys)[:k]) / cw[k - 1])


def average_precision(y, s) -> float:
    ys = _sorted(y, s)
    return _ap_sorted(ys, np.ones_like(ys))


def precision_at_top(y, s, frac: float = 0.05) -> float:
    ys = _sorted(y, s)
    return _top_sorted(ys, np.ones_like(ys), frac)


def bootstrap_ci(groups, y, s, n: int = 1000, seed: int = 7) -> dict:
    """95% CIs by resampling whole groups (country-months) with replacement."""
    order = np.argsort(-np.asarray(s, float), kind="stable")
    ys = np.asarray(y, float)[order]
    codes = pd.factorize(np.asarray(groups)[order])[0]
    n_groups = codes.max() + 1
    rng = np.random.default_rng(seed)
    aps, tops = [], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[codes].astype(float)
        aps.append(_ap_sorted(ys, w))
        tops.append(_top_sorted(ys, w, 0.05))
    ones = np.ones_like(ys)
    return {
        "ap": {"value": _ap_sorted(ys, ones), "lo": float(np.nanpercentile(aps, 2.5)), "hi": float(np.nanpercentile(aps, 97.5))},
        "top5": {"value": _top_sorted(ys, ones, 0.05), "lo": float(np.nanpercentile(tops, 2.5)), "hi": float(np.nanpercentile(tops, 97.5))},
    }


def _importance(clf: XGBClassifier, top: int = 15) -> list[dict]:
    gain = clf.get_booster().get_score(importance_type="gain")
    total = sum(gain.values()) or 1.0
    ranked = sorted(gain.items(), key=lambda kv: -kv[1])[:top]
    return [{"feature": k, "share": v / total} for k, v in ranked]


def _calibration_bins(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True)
    return [{"pred": float(r.p), "obs": float(r.y), "n": int(r.n)}
            for r in g.agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")).itertuples()]


def _logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def train_and_evaluate(df: pd.DataFrame, progress: Progress, grid: list[dict] = GRID,
                       n_boot: int = 1000, base_params: dict = BASE_PARAMS) -> dict:
    parts = split(df)
    X = {k: v[FEATURES] for k, v in parts.items()}
    y = {k: v["label"].to_numpy(int) for k, v in parts.items()}
    progress.set(status="fitting baselines", data={
        **{f"{k} rows": len(v) for k, v in parts.items()},
        **{f"{k} new spikes": int(y[k].sum()) for k in parts},
        **{f"{k} base rate": float(y[k].mean()) for k in parts},
    })
    logistic = _logistic().fit(X["train"], y["train"])
    progress.state["baselines"] = {
        "valid_base_rate": float(y["valid"].mean()),
        "rule_valid_ap": average_precision(y["valid"], rule_score(parts["valid"])),
        "logistic_valid_ap": average_precision(y["valid"], logistic.predict_proba(X["valid"])[:, 1]),
    }
    progress.log("baselines: " + ", ".join(f"{k}={v:.4f}" for k, v in progress.state["baselines"].items()))

    best = None
    for i, params in enumerate(grid):
        progress.state["current"] = {"trial": i, "params": params, "curve": []}
        progress.set(status=f"training trial {i + 1} of {len(grid)}")
        t0 = time.monotonic()
        clf = XGBClassifier(**base_params, **params, callbacks=[LiveCallback(progress)])
        clf.fit(X["train"], y["train"], eval_set=[(X["train"], y["train"]), (X["valid"], y["valid"])], verbose=False)
        ap = average_precision(y["valid"], clf.predict_proba(X["valid"])[:, 1])
        trial = {"params": params, "best_round": int(clf.best_iteration), "valid_ap": ap,
                 "seconds": time.monotonic() - t0, "curve": progress.state["current"]["curve"]}
        progress.state["trials"].append(trial)
        progress.state["current"] = None
        if best is None or ap > best[0]:
            best = (ap, clf, params)
            progress.state["importance"] = _importance(clf)
        progress.log(f"trial {i + 1}: {params} valid AP {ap:.4f} at round {trial['best_round']}")

    _, clf, params = best
    progress.set(status="calibrating")
    raw_valid = clf.predict_proba(X["valid"])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_valid, y["valid"])
    progress.state["calibration"] = _calibration_bins(iso.predict(raw_valid), y["valid"])

    progress.set(status="scoring the test set (once)")
    test = parts["test"]
    groups = test["countryiso3"].astype(str) + "|" + test["month"].dt.strftime("%Y-%m")
    scores = {
        "model": clf.predict_proba(X["test"])[:, 1],
        "rule": rule_score(test),
        "logistic": logistic.predict_proba(X["test"])[:, 1],
        "base rate": np.zeros(len(test)),
    }
    overall = {name: bootstrap_ci(groups, y["test"], s, n=n_boot) for name, s in scores.items()}
    by_year = {}
    for year, idx in test.groupby(test["month"].dt.year).indices.items():
        by_year[int(year)] = {name: {"ap": average_precision(y["test"][idx], s[idx]),
                                      "top5": precision_at_top(y["test"][idx], s[idx])}
                              for name, s in scores.items()}
    report = {
        "best_params": params,
        "best_round": int(clf.best_iteration),
        "baselines_valid": progress.state["baselines"],
        "data": progress.state["data"],
        "test": {"overall": overall, "by_year": by_year},
        "_model": clf,
        "_calibrator": iso,
    }
    progress.state["test"] = report["test"]
    progress.state["status"] = "done"
    progress.save()
    return report


def shuffled_label_ap(df: pd.DataFrame, seed: int = 7) -> tuple[float, float]:
    """Sanity check: with shuffled training labels, validation AP should be about the base rate."""
    parts = split(df)
    y_train = np.random.default_rng(seed).permutation(parts["train"]["label"].to_numpy())
    clf = XGBClassifier(n_estimators=200, max_depth=4, tree_method="hist", random_state=seed)
    clf.fit(parts["train"][FEATURES], y_train)
    y_valid = parts["valid"]["label"].to_numpy()
    return average_precision(y_valid, clf.predict_proba(parts["valid"][FEATURES])[:, 1]), float(y_valid.mean())


def _report_md(report: dict, version: str) -> str:
    lines = [f"# Evaluation — model {version}", "",
             f"Best params: `{report['best_params']}`, best round {report['best_round']}", "",
             "## Test set (scored once), 95% CIs by country-month block bootstrap", "",
             "| scorer | average precision | top-5% precision |", "|---|---|---|"]
    for name, m in report["test"]["overall"].items():
        lines.append(f"| {name} | {m['ap']['value']:.4f} [{m['ap']['lo']:.4f}, {m['ap']['hi']:.4f}] "
                     f"| {m['top5']['value']:.4f} [{m['top5']['lo']:.4f}, {m['top5']['hi']:.4f}] |")
    lines += ["", "## By test year (average precision)", "", "| year | model | rule | logistic | base rate |", "|---|---|---|---|---|"]
    for year, m in report["test"]["by_year"].items():
        lines.append(f"| {year} | " + " | ".join(f"{m[k]['ap']:.4f}" for k in ("model", "rule", "logistic", "base rate")) + " |")
    return "\n".join(lines) + "\n"


def save_model(model_dir: Path, report: dict, version: str) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report["_model"].save_model(model_dir / "model.json")
    iso = report["_calibrator"]
    (model_dir / "calibrator.json").write_text(json.dumps(
        {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}), encoding="utf-8")
    public = {k: v for k, v in report.items() if not k.startswith("_")}
    public["meta"] = {"version": version, "features": FEATURES, "trained": dt.date.today().isoformat()}
    (model_dir / "eval_report.json").write_text(json.dumps(public, indent=2, default=str), encoding="utf-8")
    (model_dir / "eval_report.md").write_text(_report_md(report, version), encoding="utf-8")


def load_model(model_dir: Path) -> tuple[XGBClassifier, Callable[[np.ndarray], np.ndarray], dict]:
    model_dir = Path(model_dir)
    clf = XGBClassifier()
    clf.load_model(model_dir / "model.json")
    cal = json.loads((model_dir / "calibrator.json").read_text(encoding="utf-8"))
    xs, ys = np.array(cal["x"]), np.array(cal["y"])
    meta = json.loads((model_dir / "eval_report.json").read_text(encoding="utf-8"))["meta"]
    return clf, (lambda p: np.interp(p, xs, ys)), meta


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/hdx"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--live", action="store_true", help="serve the live dashboard while training")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--reuse-alps", action="store_true", help="load data/alps.parquet instead of recomputing")
    ap.add_argument("--quick", action="store_true", help="one trial, 200 bootstrap resamples (smoke run)")
    args = ap.parse_args()

    from spikewarn.alps import compute_alps
    from spikewarn.fetch import load_panel
    from spikewarn.pipeline import build_dataset, training_rows

    run_dir = args.runs / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    progress = Progress(run_dir, {"grid": GRID[:1] if args.quick else GRID, "base_params": BASE_PARAMS})
    if args.live:
        from spikewarn.dashboard.serve import serve
        serve(args.runs, args.port)
        print(f"Live dashboard: http://localhost:{args.port}/", flush=True)
    progress.set(status="loading data")
    panel = load_panel(args.cache)
    alps_path = args.cache.parent / "alps.parquet"
    if args.reuse_alps and alps_path.exists():
        alps_df = pd.read_parquet(alps_path)
    else:
        progress.set(status="computing ALPS")
        alps_df = compute_alps(panel)
        alps_df.to_parquet(alps_path)
    progress.set(status="building features")
    rows = training_rows(*build_dataset(panel, alps_df))
    progress.log(f"{len(rows):,} labelled rows")
    shuffled, base = shuffled_label_ap(rows)
    progress.log(f"shuffled-label check: valid AP {shuffled:.4f} vs base rate {base:.4f}")
    report = train_and_evaluate(rows, progress, grid=GRID[:1] if args.quick else GRID,
                                n_boot=200 if args.quick else 1000)
    report["shuffled_label_check"] = {"valid_ap": shuffled, "valid_base_rate": base}
    version = f"{dt.date.today():%Y%m%d}-{_git_sha()}"
    save_model(args.models, report, version)
    progress.log(f"saved model {version} to {args.models}")
    if args.live:
        print("Training done; dashboard still up. Ctrl+C to exit.", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_model.py -v`
Expected: 7 passed

- [ ] **Step 7: Run the full suite and commit**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all tests pass.

```bash
git add src/spikewarn/pipeline.py src/spikewarn/model.py tests/conftest.py tests/test_model.py
git commit -m "Add XGBoost training with baselines, calibration and block-bootstrap evaluation

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Scoring, prediction log and outcomes

**Files:**
- Create: `src/spikewarn/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: `model.load_model`, `model.average_precision`, `model.precision_at_top`, `features.FEATURES`
- Produces:
  - `score.LOG_KEY = ["month", "series_id", "model_version"]`, `score.LOG_COLUMNS: list[str]`
  - `score.score_latest(feats: pd.DataFrame, model_dir: Path, latest_month: pd.Timestamp, scored_at: str) -> pd.DataFrame` (LOG_COLUMNS, `outcome` NaN)
  - `score.upsert_log(log: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame` (existing rows win)
  - `score.resolve_outcomes(log: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame`
  - `score.live_scorecard(log: pd.DataFrame) -> dict`, returning `{"resolved", "spikes", "ap", "top5"}` (metrics None when there are no resolved spikes)
  - `score.pull_log(repo_id: str, token: str | None) -> pd.DataFrame`, `score.push_log(log: pd.DataFrame, repo_id: str, token: str, workdir: Path) -> None`

- [ ] **Step 1: Write the failing tests**

`tests/test_score.py`:
```python
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.isotonic import IsotonicRegression

from spikewarn import model, score
from spikewarn.features import FEATURES


def feats_frame():
    months = pd.to_datetime(["2026-06-01", "2026-07-01", "2026-08-01", "2026-03-01"])
    df = pd.DataFrame({
        "series_id": ["a", "a", "b", "c"], "month": months, "countryiso3": "MLI",
        "band": "normal", "market": ["M<1>", "M<1>", "M2", "M3"], "commodity": "Maize",
        "pricetype": "Retail", "latitude": 10.0, "longitude": 20.0,
    })
    for f in FEATURES:
        df[f] = 0.1
    return df


def tiny_model(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    y = (X["alps_0"] > 0.5).astype(int)
    clf = XGBClassifier(n_estimators=10, max_depth=2).fit(X, y)
    iso = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(X)[:, 1], y)
    report = {"best_params": {}, "best_round": 9, "test": {"overall": {}, "by_year": {}},
              "_model": clf, "_calibrator": iso}
    model.save_model(tmp_path, report, version="v1")
    return tmp_path


def test_score_latest_takes_newest_month_per_series_and_drops_stale(tmp_path):
    out = score.score_latest(feats_frame(), tiny_model(tmp_path), pd.Timestamp("2026-08-01"), "2026-09-30")
    assert sorted(out["series_id"]) == ["a", "b"]           # c is 5 months stale
    assert out.set_index("series_id").loc["a", "month"] == pd.Timestamp("2026-07-01")
    assert list(out.columns) == score.LOG_COLUMNS
    assert out["risk"].between(0, 1).all() and out["model_version"].eq("v1").all()


def test_upsert_is_idempotent_and_keeps_existing(tmp_path):
    new = score.score_latest(feats_frame(), tiny_model(tmp_path), pd.Timestamp("2026-08-01"), "first")
    log = score.upsert_log(score.upsert_log(pd.DataFrame(columns=score.LOG_COLUMNS), new), new)
    again = new.assign(scored_at="second")
    log = score.upsert_log(log, again)
    assert len(log) == 2 and log["scored_at"].eq("first").all()


def test_resolve_outcomes_fills_only_closed_windows():
    log = pd.DataFrame({"month": pd.to_datetime(["2026-01-01", "2026-06-01"]), "series_id": ["a", "a"],
                        "model_version": "v1", "outcome": [np.nan, np.nan]})
    labs = pd.DataFrame({"series_id": ["a", "a"], "month": pd.to_datetime(["2026-01-01", "2026-06-01"]),
                         "label": [1.0, np.nan]})
    out = score.resolve_outcomes(log, labs)
    assert out["outcome"].iloc[0] == 1.0 and np.isnan(out["outcome"].iloc[1])


def test_live_scorecard_handles_no_resolved_rows():
    card = score.live_scorecard(pd.DataFrame(columns=score.LOG_COLUMNS))
    assert card == {"resolved": 0, "spikes": 0, "ap": None, "top5": None}


def test_pull_log_returns_empty_when_file_missing(monkeypatch):
    from huggingface_hub.errors import EntryNotFoundError

    def missing(*a, **k):
        raise EntryNotFoundError("no file")

    monkeypatch.setattr(score, "hf_hub_download", missing)
    log = score.pull_log("user/repo", None)
    assert log.empty and list(log.columns) == score.LOG_COLUMNS
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_score.py -v`
Expected: FAIL with `ImportError: cannot import name 'score'`

- [ ] **Step 3: Implement `score.py`**

`src/spikewarn/score.py`:
```python
"""Score the latest month with the frozen model; keep a prediction log that grades itself.

The log's key is (month, series_id, model_version). Upserts keep the existing row,
so re-runs and no-new-data weeks change nothing. Outcomes are filled in once each
row's 3-month window has closed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

from spikewarn.features import FEATURES
from spikewarn.model import average_precision, load_model, precision_at_top

LOG_FILE = "predictions.parquet"
LOG_KEY = ["month", "series_id", "model_version"]
LOG_COLUMNS = [
    "month", "series_id", "model_version", "risk", "countryiso3", "market", "commodity",
    "pricetype", "alps_0", "band", "latitude", "longitude", "scored_at", "outcome",
]
MAX_STALE_MONTHS = 2


def score_latest(feats: pd.DataFrame, model_dir: Path, latest_month: pd.Timestamp, scored_at: str) -> pd.DataFrame:
    fresh = feats[feats["month"] >= latest_month - pd.DateOffset(months=MAX_STALE_MONTHS)]
    rows = fresh.sort_values("month").groupby("series_id").tail(1).copy()
    clf, calibrate, meta = load_model(model_dir)
    rows["risk"] = calibrate(clf.predict_proba(rows[FEATURES])[:, 1]) if len(rows) else []
    rows["model_version"] = meta["version"]
    rows["scored_at"] = scored_at
    rows["outcome"] = np.nan
    return rows[LOG_COLUMNS].reset_index(drop=True)


def upsert_log(log: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    frames = [f for f in (log, new) if len(f)]
    if not frames:
        return pd.DataFrame(columns=LOG_COLUMNS)
    combined = pd.concat(frames, ignore_index=True)
    combined["month"] = pd.to_datetime(combined["month"])
    return combined.drop_duplicates(LOG_KEY, keep="first").reset_index(drop=True)[LOG_COLUMNS]


def resolve_outcomes(log: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame:
    known = labs.dropna(subset=["label"])[["series_id", "month", "label"]]
    out = log.merge(known, on=["series_id", "month"], how="left")
    out["outcome"] = out["outcome"].astype(float).fillna(out["label"])
    return out.drop(columns="label")


def live_scorecard(log: pd.DataFrame) -> dict:
    resolved = log.dropna(subset=["outcome"])
    y = resolved["outcome"].to_numpy(int)
    spikes = int(y.sum())
    if spikes == 0:
        return {"resolved": len(resolved), "spikes": 0, "ap": None, "top5": None}
    s = resolved["risk"].to_numpy(float)
    return {"resolved": len(resolved), "spikes": spikes,
            "ap": average_precision(y, s), "top5": precision_at_top(y, s)}


def pull_log(repo_id: str, token: str | None) -> pd.DataFrame:
    try:
        path = hf_hub_download(repo_id, LOG_FILE, repo_type="dataset", token=token)
    except (EntryNotFoundError, RepositoryNotFoundError):
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_parquet(path)


def push_log(log: pd.DataFrame, repo_id: str, token: str, workdir: Path) -> None:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / LOG_FILE
    log.to_parquet(path, index=False)
    HfApi(token=token).upload_file(path_or_fileobj=str(path), path_in_repo=LOG_FILE,
                                   repo_id=repo_id, repo_type="dataset",
                                   commit_message="Weekly prediction log update")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_score.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/spikewarn/score.py tests/test_score.py
git commit -m "Add scoring, idempotent prediction log and outcome resolution

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Public site

**Files:**
- Create: `src/spikewarn/site.py`, `src/spikewarn/site_template.html`
- Test: `tests/test_site.py`

**Interfaces:**
- Consumes: the `score.LOG_COLUMNS` frame, the `score.live_scorecard` dict, and `models/eval_report.json`
- Produces: `site.build_site(out_dir: Path, scores: pd.DataFrame, scorecard: dict, eval_report: dict, data_through: pd.Timestamp, last_run: str, lag_months: int) -> Path` (writes `out_dir/index.html`)

- [ ] **Step 1: Write the failing test**

`tests/test_site.py`:
```python
import json

import pandas as pd

from spikewarn import site


def test_site_embeds_escaped_data_and_attribution(tmp_path):
    scores = pd.DataFrame({
        "month": pd.to_datetime(["2026-08-01"]), "series_id": ["1|51|Retail|KG|XOF"], "model_version": ["v1"],
        "risk": [0.42], "countryiso3": ["MLI"], "market": ['Bad </script><b>"&'], "commodity": ["Maize"],
        "pricetype": ["Retail"], "alps_0": [0.6], "band": ["stress"], "latitude": [10.0], "longitude": [20.0],
        "scored_at": ["2026-09-30"], "outcome": [float("nan")],
    })
    report = {"test": {"overall": {"model": {"ap": {"value": 0.3, "lo": 0.25, "hi": 0.35},
                                             "top5": {"value": 0.5, "lo": 0.4, "hi": 0.6}}}},
              "meta": {"version": "v1"}}
    path = site.build_site(tmp_path, scores, {"resolved": 0, "spikes": 0, "ap": None, "top5": None},
                           report, pd.Timestamp("2026-08-01"), "2026-09-30T06:00:00Z", 1)
    html = path.read_text(encoding="utf-8")
    assert html.count("</script>") == html.count("<script")          # no early script close
    assert "CC BY-IGO" in html and "leaflet@1.9.4" in html
    payload = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    assert data["scores"][0]["market"] == 'Bad </script><b>"&'
    assert data["data_through"] == "2026-08"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/Scripts/python -m pytest tests/test_site.py -v`
Expected: FAIL with `ImportError: cannot import name 'site'`

- [ ] **Step 3: Implement `site.py` and the template**

`src/spikewarn/site.py`:
```python
"""Build the static public page: map, top-risk table, scorecard, methods, attribution."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("site_template.html")


def build_site(out_dir: Path, scores: pd.DataFrame, scorecard: dict, eval_report: dict,
               data_through: pd.Timestamp, last_run: str, lag_months: int) -> Path:
    rows = scores.sort_values("risk", ascending=False).assign(month=lambda d: d["month"].dt.strftime("%Y-%m"))
    cols = ["market", "countryiso3", "commodity", "pricetype", "band", "alps_0", "risk", "latitude", "longitude", "month"]
    payload = {
        "scores": json.loads(rows[cols].to_json(orient="records")),
        "scorecard": scorecard,
        "test": eval_report.get("test", {}).get("overall", {}).get("model"),
        "test_rule": eval_report.get("test", {}).get("overall", {}).get("rule"),
        "model_version": eval_report.get("meta", {}).get("version"),
        "data_through": f"{data_through:%Y-%m}",
        "last_run": last_run,
        "lag_months": lag_months,
    }
    data = json.dumps(payload).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
```

`src/spikewarn/site_template.html`:
```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Food Price Spike Warning</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root { --bg:#fff; --fg:#1a1a1a; --muted:#666; --card:#f4f4f6; --line:#ddd; --low:#2563eb; --mid:#d97706; --high:#dc2626; }
@media (prefers-color-scheme: dark) { :root { --bg:#111; --fg:#eee; --muted:#9a9a9a; --card:#1c1c1f; --line:#333; } }
body { margin:0 auto; padding:16px; max-width:1100px; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:16px; margin:24px 0 8px; }
.muted { color:var(--muted); } .card { background:var(--card); border-radius:8px; padding:12px; }
#map { height:420px; border-radius:8px; }
.tablewrap { overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
th, td { padding:5px 8px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }
td.num { text-align:right; }
.grid { display:grid; gap:12px; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); }
</style>
</head>
<body>
<h1>Food Price Spike Warning</h1>
<p class="muted" id="fresh"></p>
<p>Each week this page estimates, for every WFP-monitored market and staple food currently <em>not</em> in a price spike, the chance that its price moves into WFP's <strong>alert or crisis</strong> band (ALPS ≥ 1) within the next three months.</p>
<div id="map"></div>
<h2>Highest risk this month</h2>
<div class="tablewrap"><table id="top"></table></div>
<h2>How well is it doing?</h2>
<div class="grid">
  <div class="card"><strong>Test set (2022 onward, scored once)</strong><div id="testres"></div></div>
  <div class="card"><strong>Live predictions graded so far</strong><div id="liveres"></div></div>
</div>
<h2>Method</h2>
<p>ALPS (WFP's Alert for Price Spikes) compares each month's price with the price expected from its own seasonal pattern and trend, fit only on earlier months. The model is an XGBoost classifier using the market's recent ALPS path and price changes, nearby markets' ALPS (within 250 km, previous month), the national share of markets under stress, currency moves, and season. It is compared against a simple rule ("in stress and rising") and logistic regression. The full write-up and code are in the project repository.</p>
<p class="muted">Data: World Food Programme, via the Humanitarian Data Exchange (CC BY-IGO). This is an independent project, not a WFP product.</p>
<script>
const DATA = /*DATA*/null;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pct = (x) => x == null ? "–" : `${(100 * x).toFixed(1)}%`;
const f3 = (x) => x == null ? "–" : Number(x).toFixed(3);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const colour = (r) => r >= 0.3 ? css("--high") : r >= 0.1 ? css("--mid") : css("--low");
document.getElementById("fresh").textContent =
  `Data through ${DATA.data_through} · last run ${DATA.last_run} · model ${DATA.model_version} · HDX publishes about ${DATA.lag_months} month(s) behind`;
const map = L.map("map").setView([10, 20], 3);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution:"© OpenStreetMap contributors" }).addTo(map);
for (const r of [...DATA.scores].reverse()) {
  if (r.latitude == null || r.longitude == null) continue;
  L.circleMarker([r.latitude, r.longitude], { radius:5, color:colour(r.risk), fillOpacity:0.8, weight:1 })
    .bindPopup(`<strong>${esc(r.market)}</strong> (${esc(r.countryiso3)})<br>${esc(r.commodity)}, ${esc(r.pricetype)}<br>risk ${pct(r.risk)} · now ${esc(r.band)}`)
    .addTo(map);
}
document.getElementById("top").innerHTML = "<tr><th>Market</th><th>Country</th><th>Food</th><th>Type</th><th>Now</th><th>Data month</th><th>Risk</th></tr>" +
  DATA.scores.slice(0, 50).map((r) => `<tr><td>${esc(r.market)}</td><td>${esc(r.countryiso3)}</td><td>${esc(r.commodity)}</td><td>${esc(r.pricetype)}</td><td>${esc(r.band)}</td><td>${esc(r.month)}</td><td class="num">${pct(r.risk)}</td></tr>`).join("");
const t = DATA.test, tr = DATA.test_rule;
document.getElementById("testres").innerHTML = t ?
  `<p>Average precision ${f3(t.ap.value)} [${f3(t.ap.lo)}, ${f3(t.ap.hi)}]${tr ? ` vs rule ${f3(tr.ap.value)}` : ""}<br>Top-5% precision ${pct(t.top5.value)}</p>` : "<p>–</p>";
const s = DATA.scorecard;
document.getElementById("liveres").innerHTML = s.spikes ?
  `<p>${s.resolved.toLocaleString()} predictions resolved, ${s.spikes} new spikes<br>Average precision ${f3(s.ap)} · top-5% precision ${pct(s.top5)}</p>` :
  `<p>${s.resolved.toLocaleString()} predictions resolved so far. Outcomes arrive three months after each prediction.</p>`;
</script>
</body>
</html>
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/Scripts/python -m pytest tests/test_site.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add src/spikewarn/site.py src/spikewarn/site_template.html tests/test_site.py
git commit -m "Add static public page with map, top-risk table and scorecard

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Weekly command, freshness guard, workflows and README

**Files:**
- Create: `src/spikewarn/__main__.py`, `.github/workflows/weekly.yml`, `.github/workflows/train.yml`, `README.md`, `LICENSE`
- Test: `tests/test_weekly.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `class __main__.StaleDataError(RuntimeError)`
  - `__main__.check_freshness(latest_month: pd.Timestamp, today: dt.date, max_months: int = 3) -> None`
  - `__main__.weekly(cache: Path, models: Path, site_dir: Path, hf_repo: str, token: str | None, today: dt.date) -> None`
  - CLI: `python -m spikewarn weekly --cache data/hdx --models models --site _site --hf-repo <user/repo>`

- [ ] **Step 1: Write the failing tests**

`tests/test_weekly.py`:
```python
import datetime as dt

import numpy as np
import pandas as pd
import pytest

import spikewarn.__main__ as cli
from spikewarn import score
from tests.test_score import tiny_model


def panel(n_months=48):
    rows = []
    months = pd.date_range("2022-09-01", periods=n_months, freq="MS")   # through 2026-08
    rng = np.random.default_rng(0)
    for mid, lat in ((1, 10.0), (2, 10.5)):
        for i, m in enumerate(months):
            rows.append(dict(series_id=f"{mid}|51|Retail|KG|XOF", month=m,
                             price=100 + 0.5 * i + 10 * np.sin(i / 1.9) + rng.normal(0, 1),
                             usdprice=0.2, countryiso3="MLI", market=f"M{mid}", latitude=lat, longitude=20.0,
                             category="cereals and tubers", commodity="Maize", market_id=mid,
                             commodity_id=51, pricetype="Retail", unit="KG", currency="XOF"))
    return pd.DataFrame(rows)


def test_freshness_guard():
    cli.check_freshness(pd.Timestamp("2026-08-01"), dt.date(2026, 9, 30))
    with pytest.raises(cli.StaleDataError):
        cli.check_freshness(pd.Timestamp("2026-05-01"), dt.date(2026, 9, 30))


def test_weekly_end_to_end_is_idempotent(tmp_path, monkeypatch):
    models = tiny_model(tmp_path / "models")
    store = {}
    monkeypatch.setattr(cli, "load_panel", lambda cache, refresh_years=None: panel())
    monkeypatch.setattr(cli, "pull_log", lambda repo, token: store.get("log", pd.DataFrame(columns=score.LOG_COLUMNS)))
    monkeypatch.setattr(cli, "push_log", lambda log, repo, token, workdir: store.__setitem__("log", log))
    for _ in range(2):
        cli.weekly(tmp_path / "hdx", models, tmp_path / "site", "user/repo", "tok", dt.date(2026, 9, 30))
    assert len(store["log"]) == store["log"]["series_id"].nunique() > 0
    assert (tmp_path / "site" / "index.html").exists()


def test_weekly_publishes_nothing_when_stale(tmp_path, monkeypatch):
    models = tiny_model(tmp_path / "models")
    pushed = []
    monkeypatch.setattr(cli, "load_panel", lambda cache, refresh_years=None: panel(40))   # through 2025-12
    monkeypatch.setattr(cli, "pull_log", lambda repo, token: pd.DataFrame(columns=score.LOG_COLUMNS))
    monkeypatch.setattr(cli, "push_log", lambda *a, **k: pushed.append(1))
    with pytest.raises(cli.StaleDataError):
        cli.weekly(tmp_path / "hdx", models, tmp_path / "site", "user/repo", "tok", dt.date(2026, 9, 30))
    assert not pushed and not (tmp_path / "site").exists()
```

Also create an empty `tests/__init__.py` so `from tests.test_score import tiny_model` resolves.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_weekly.py -v`
Expected: FAIL with `AttributeError: module 'spikewarn.__main__' has no attribute 'check_freshness'`, or an ImportError.

- [ ] **Step 3: Implement `__main__.py`**

`src/spikewarn/__main__.py`:
```python
"""Weekly job: fetch → ALPS → features → score → log → outcomes → HF → site.

    python -m spikewarn weekly --cache data/hdx --models models --site _site --hf-repo user/repo

Any failure before the HF push publishes nothing. Stale data (> 3 months behind)
fails the run on purpose, so a dead source is loud instead of silently frozen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import pandas as pd

from spikewarn.alps import compute_alps
from spikewarn.fetch import load_panel, measure_lag_months
from spikewarn.pipeline import build_dataset
from spikewarn.score import live_scorecard, pull_log, push_log, resolve_outcomes, score_latest, upsert_log
from spikewarn.site import build_site


class StaleDataError(RuntimeError):
    """HDX data is further behind than the freshness guard allows."""


def check_freshness(latest_month: pd.Timestamp, today: dt.date, max_months: int = 3) -> None:
    behind = (today.year * 12 + today.month) - (latest_month.year * 12 + latest_month.month)
    if behind > max_months:
        raise StaleDataError(f"latest data month {latest_month:%Y-%m} is {behind} months behind {today}")


def weekly(cache: Path, models: Path, site_dir: Path, hf_repo: str, token: str | None, today: dt.date) -> None:
    panel = load_panel(cache, refresh_years={today.year, today.year - 1})
    latest = panel["month"].max()
    check_freshness(latest, today)
    alps_df = compute_alps(panel)
    feats, labs = build_dataset(panel, alps_df)
    now = dt.datetime.now(dt.UTC).isoformat(timespec="minutes")
    scores = score_latest(feats, models, latest, now)
    log = resolve_outcomes(upsert_log(pull_log(hf_repo, token), scores), labs)
    push_log(log, hf_repo, token, cache.parent / "log")
    report = json.loads((Path(models) / "eval_report.json").read_text(encoding="utf-8"))
    build_site(site_dir, scores, live_scorecard(log), report, latest, now, measure_lag_months(latest, today))
    print(f"scored {len(scores):,} series; log has {len(log):,} rows; data through {latest:%Y-%m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(prog="spikewarn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weekly")
    w.add_argument("--cache", type=Path, default=Path("data/hdx"))
    w.add_argument("--models", type=Path, default=Path("models"))
    w.add_argument("--site", type=Path, default=Path("_site"))
    w.add_argument("--hf-repo", required=True)
    args = ap.parse_args()
    weekly(args.cache, args.models, args.site, args.hf_repo, os.environ.get("HF_TOKEN"), dt.date.today())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest tests/test_weekly.py -v`
Expected: 3 passed

- [ ] **Step 5: Write the workflows**

`.github/workflows/weekly.yml`:
```yaml
name: weekly
on:
  schedule:
    - cron: "0 6 * * 3"   # Wednesdays 06:00 UTC
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: weekly
  cancel-in-progress: false
jobs:
  run:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deploy.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install -e ".[dev]"
      - run: pytest -q
      - uses: actions/cache@v4
        with:
          path: data/hdx
          key: hdx-${{ github.run_id }}
          restore-keys: hdx-
      - run: python -u -m spikewarn weekly --cache data/hdx --models models --site _site --hf-repo "${{ vars.HF_DATASET_REPO }}"
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
      - uses: actions/upload-pages-artifact@v3
        with:
          path: _site
      - id: deploy
        uses: actions/deploy-pages@v4
```

`.github/workflows/train.yml`:
```yaml
name: train
on: workflow_dispatch
permissions:
  contents: write
  pull-requests: write
jobs:
  train:
    runs-on: ubuntu-latest
    timeout-minutes: 180
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: pip
      - run: pip install -e ".[dev]"
      - run: pytest -q
      - uses: actions/cache@v4
        with:
          path: data/hdx
          key: hdx-${{ github.run_id }}
          restore-keys: hdx-
      - run: python -u -m spikewarn.model --cache data/hdx --runs runs --models models
      - uses: actions/upload-artifact@v4
        with:
          name: training-run
          path: runs/
      - uses: peter-evans/create-pull-request@v6
        with:
          branch: retrain/${{ github.run_id }}
          title: "Retrain model"
          body: "Automated retrain. Review `models/eval_report.md` before merging. Replay training: download the `training-run` artifact into `runs/` and run `python -m spikewarn.dashboard.serve runs`."
          add-paths: models/
          commit-message: "Retrain model"
```

- [ ] **Step 6: Write the README and LICENSE**

`LICENSE`: the MIT license text with `Copyright (c) 2026 Zander Luke`.

`README.md`:
```markdown
# Food Price Spike Warning

Predicts which WFP-monitored food markets will move into a **new** price spike (WFP ALPS alert or crisis) within the next three months, and grades its own live predictions as outcomes arrive.

- **Live page:** GitHub Pages for this repo (updated weekly)
- **Prediction log:** public Hugging Face dataset (see `HF_DATASET_REPO`)
- **Design:** `docs/superpowers/specs/2026-09-29-food-price-spike-warning-design.md`
- **Results:** `models/eval_report.md`

## How it works

1. Fetch WFP market prices from HDX (`global-wfp-food-prices`).
2. Compute ALPS point in time: each month's price against a seasonal-trend fit on *earlier* months only.
3. Label new spikes: a market in normal/stress whose ALPS reaches alert/crisis within 3 months.
4. Train XGBoost on the market's own ALPS path, nearby markets (previous month), national stress share, currency moves and season. Compare with a rule baseline and logistic regression, using a time split (test = 2022 onward, scored once).

## Run locally

    C:/ProgramData/anaconda3/python.exe -m venv .venv      # any Python >= 3.11
    .venv/Scripts/python -m pip install -e ".[dev]"
    .venv/Scripts/python -m pytest -q
    .venv/Scripts/python -m spikewarn.model --live          # train; watch http://localhost:8765/

The live training dashboard shows learning curves, trials, feature importance and calibration as training runs. Test-set results appear only after training finishes.

## Data and license

Data: World Food Programme, via the Humanitarian Data Exchange (CC BY-IGO). This is an independent project, not a WFP product. Code: MIT.
```

- [ ] **Step 7: Run the full suite and commit**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all tests pass.

```bash
git add src/spikewarn/__main__.py tests/__init__.py tests/test_weekly.py .github README.md LICENSE
git commit -m "Add weekly job with freshness guard, CI workflows and README

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Real training run, watched live — checkpoint

- [ ] **Step 1: Smoke run**

Run: `.venv/Scripts/python -u -m spikewarn.model --live --reuse-alps --quick`
Open `http://localhost:8765/`. Expected: the status line moves through loading → features → baselines → trial 1 → calibrating → scoring → done; curves draw live; the test card appears only at `done`. Ctrl+C when done.

- [ ] **Step 2: Full run**

Run: `.venv/Scripts/python -u -m spikewarn.model --live --reuse-alps`
Expected: 4 trials, and `models/eval_report.md` written. Check the shuffled-label line in the log: validation AP should be about the base rate. If it's well above, there's a leak, so stop and investigate before reading any other result.

- [ ] **Step 3: Commit the model and STOP for the user**

```bash
git add models/
git commit -m "Train first model

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Show the user `models/eval_report.md` against the goal agreed in Task 4. Then use the `experiment-writeup` skill for the README results section, whether the result is positive or null.

---

### Task 13: Publish (outward-facing — needs the user's explicit OK first)

- [ ] **Step 1: Ask the user to approve each item:** create the public GitHub repo `food-price-spike-warning`; create the public HF dataset; set the `HF_TOKEN` secret and the `HF_DATASET_REPO` variable; enable Pages (source: GitHub Actions).
- [ ] **Step 2: After approval:** `gh repo create Zanderl1987/food-price-spike-warning --public --source . --push`; create the dataset with `HfApi().create_repo(repo_id, repo_type="dataset", private=False)`; `gh secret set HF_TOKEN`; `gh variable set HF_DATASET_REPO --body <user/repo>`; enable Pages via `gh api -X POST repos/Zanderl1987/food-price-spike-warning/pages -f build_type=workflow`.
- [ ] **Step 3: Trigger `weekly` once** (`gh workflow run weekly`), watch it with `gh run watch`, and open the Pages URL to confirm the map, table and freshness line render.
