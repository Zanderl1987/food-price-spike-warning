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
    report = json.loads((Path(models) / "eval_report.json").read_text(encoding="utf-8"))
    build_site(site_dir, scores, live_scorecard(log), report, latest, now, measure_lag_months(latest, today))
    push_log(log, hf_repo, token, cache.parent / "log")   # the one irreversible write goes last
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
