"""Build the static public page: map, top-risk table, scorecard, methods, attribution."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from spikewarn.progress import _clean

TEMPLATE = Path(__file__).with_name("site_template.html")


def build_site(out_dir: Path, scores: pd.DataFrame, scorecard: dict, eval_report: dict,
               data_through: pd.Timestamp, last_run: str, lag_months: int) -> Path:
    rows = scores.sort_values("risk", ascending=False).assign(month=lambda d: pd.to_datetime(d["month"]).dt.strftime("%Y-%m"))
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
    data = json.dumps(_clean(payload), allow_nan=False).replace("</", "<\\/")
    template_text = TEMPLATE.read_text(encoding="utf-8")
    if "/*DATA*/null" not in template_text:
        raise ValueError("site template is missing the /*DATA*/null placeholder")
    html = template_text.replace("/*DATA*/null", data)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
