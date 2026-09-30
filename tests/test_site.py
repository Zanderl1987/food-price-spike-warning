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
