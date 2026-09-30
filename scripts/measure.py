"""Measure new-spike base rates and HDX publication lag before any modelling.

    .venv/Scripts/python -u scripts/measure.py
"""
import datetime as dt
import time
from pathlib import Path

import pandas as pd

from spikewarn import alps, fetch, labels

T0 = time.time()


def stage(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def date_parse_check(cache_dir: Path) -> tuple[int, int, list[str]]:
    """Raw data rows vs rows whose date parses as %Y-%m-%d (HXL '#date' row excluded)."""
    total = ok = 0
    bad: list[str] = []
    for path in sorted(cache_dir.glob("wfp_*.csv")):
        d = pd.read_csv(path, usecols=["date"], dtype=str, low_memory=False)["date"]
        d = d[d != "#date"]
        parsed = pd.to_datetime(d, format="%Y-%m-%d", errors="coerce")
        total += len(d)
        ok += int(parsed.notna().sum())
        bad.extend(d[parsed.isna()].head(5).tolist())
    return total, ok, bad[:10]


today = dt.date.today()
stage("loading panel")
panel = fetch.load_panel(Path("data/hdx"), refresh_years={today.year, today.year - 1})
raw_rows, parsed_rows, bad_samples = date_parse_check(Path("data/hdx"))
stage(f"panel loaded; date check {parsed_rows}/{raw_rows}; bad samples {bad_samples}")
latest = panel["month"].max()
lag = fetch.measure_lag_months(latest, today)
stage("computing ALPS")
a = alps.compute_alps(panel)
stage("ALPS done")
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
    f"- Raw rows read: {raw_rows:,}; rows with parseable date: {parsed_rows:,} "
    f"({(raw_rows - parsed_rows) / max(raw_rows, 1):.4%} unparseable)",
    f"- ALPS computable: {a['alps'].notna().mean():.1%} of series-months", "",
    "## Band counts", "", bands.to_markdown(), "",
    "## New-spike labels by split", "", by_split.to_markdown(floatfmt=".4f"), "",
    "## By year", "", by_year.to_markdown(floatfmt=".4f"), "",
]
Path("docs/measurements.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
stage("done")
