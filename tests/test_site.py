import json

import numpy as np
import pandas as pd
import pytest

from spikewarn import site, score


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
    assert "const DATA = {" in html
    payload = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    assert data["scores"][0]["market"] == 'Bad </script><b>"&'
    assert data["data_through"] == "2026-08"


def test_site_raises_on_missing_placeholder(tmp_path):
    scores = pd.DataFrame(columns=score.LOG_COLUMNS)
    report = {"test": {"overall": {"model": {"ap": {"value": 0.3, "lo": 0.25, "hi": 0.35},
                                             "top5": {"value": 0.5, "lo": 0.4, "hi": 0.6}}}},
              "meta": {"version": "v1"}}
    bad_template = tmp_path / "bad_template.html"
    bad_template.write_text("<html></html>", encoding="utf-8")

    original_template = site.TEMPLATE
    try:
        site.TEMPLATE = bad_template
        with pytest.raises(ValueError, match="site template is missing the /\\*DATA\\*/null placeholder"):
            site.build_site(tmp_path / "out", scores, {"resolved": 0, "spikes": 0, "ap": None, "top5": None},
                           report, pd.Timestamp("2026-08-01"), "2026-09-30T06:00:00Z", 1)
    finally:
        site.TEMPLATE = original_template


def test_site_handles_empty_scores(tmp_path):
    scores = pd.DataFrame(columns=score.LOG_COLUMNS)
    report = {"test": {"overall": {"model": {"ap": {"value": 0.3, "lo": 0.25, "hi": 0.35},
                                             "top5": {"value": 0.5, "lo": 0.4, "hi": 0.6}}}},
              "meta": {"version": "v1"}}
    path = site.build_site(tmp_path, scores, {"resolved": 0, "spikes": 0, "ap": None, "top5": None},
                           report, pd.Timestamp("2026-08-01"), "2026-09-30T06:00:00Z", 1)
    html = path.read_text(encoding="utf-8")
    payload = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    assert data["scores"] == []


def test_site_sanitizes_nan_and_numpy_types(tmp_path):
    scores = pd.DataFrame({
        "month": pd.to_datetime(["2026-08-01"]), "series_id": ["1|51|Retail|KG|XOF"], "model_version": ["v1"],
        "risk": [np.float32(0.42)], "countryiso3": ["MLI"], "market": ["Test"], "commodity": ["Maize"],
        "pricetype": ["Retail"], "alps_0": [0.6], "band": ["stress"], "latitude": [10.0], "longitude": [20.0],
        "scored_at": ["2026-09-30"], "outcome": [float("nan")],
    })
    report = {"test": {"overall": {"model": {"ap": {"value": np.float32(0.3), "lo": 0.25, "hi": 0.35},
                                             "top5": {"value": 0.5, "lo": 0.4, "hi": 0.6}}}},
              "meta": {"version": "v1"}}
    path = site.build_site(tmp_path, scores, {"resolved": 0, "spikes": 0, "ap": float("nan"), "top5": None},
                           report, pd.Timestamp("2026-08-01"), "2026-09-30T06:00:00Z", 1)
    html = path.read_text(encoding="utf-8")
    payload = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    # Verify JSON is valid and contains expected values
    assert data["test"]["ap"]["value"] == pytest.approx(0.3)  # numpy float32 converted to Python float
    assert data["scorecard"]["ap"] is None  # NaN converted to None
    assert data["scores"][0]["risk"] == pytest.approx(0.42)  # numpy float32 converted
