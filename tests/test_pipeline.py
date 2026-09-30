import numpy as np
import pandas as pd

from spikewarn.alps import compute_alps
from spikewarn.pipeline import build_dataset


def two_country_panel():
    rows = []
    months = pd.date_range("2022-09-01", periods=48, freq="MS")    # through 2026-08
    rng = np.random.default_rng(0)
    for mid, iso, lat, n in ((1, "AAA", 10.0, 48), (2, "BBB", 10.5, 46)):   # BBB stops at 2026-06
        for i, m in enumerate(months[:n]):
            rows.append(dict(series_id=f"{mid}|51|Retail|KG|XOF", month=m,
                             price=100 + 0.5 * i + 10 * np.sin(i / 1.9) + rng.normal(0, 1),
                             usdprice=0.2, countryiso3=iso, market=f"M{mid}", latitude=lat, longitude=20.0,
                             category="cereals and tubers", commodity="Maize", market_id=mid,
                             commodity_id=51, pricetype="Retail", unit="KG", currency="XOF"))
    return pd.DataFrame(rows)


def test_build_dataset_closes_windows_per_country():
    panel = two_country_panel()
    _, labs = build_dataset(panel, compute_alps(panel))
    labs = labs.set_index(["series_id", "month"])["label"]
    a, b = "1|51|Retail|KG|XOF", "2|51|Retail|KG|XOF"
    b_last = pd.Timestamp("2026-06-01")
    open_b = [t for (sid, t) in labs.index if sid == b and t + pd.DateOffset(months=3) > b_last]
    assert open_b, "fixture must produce B rows with windows past B's last month"
    assert all(np.isnan(labs[(b, t)]) for t in open_b)
    same_t_a = [t for t in open_b if (a, t) in labs.index and t + pd.DateOffset(months=3) <= pd.Timestamp("2026-08-01")]
    assert same_t_a, "fixture must produce A rows at the same months"
    assert all(not np.isnan(labs[(a, t)]) for t in same_t_a)
