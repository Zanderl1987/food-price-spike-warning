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


def test_other_markets_same_month_rows_do_not_change_features():
    panel, al = make([(1, 10, 20, 51, [0.1, 0.2, 0.3, 0.1, 0.2, 0.1]),
                      (2, 10, 20.5, 51, [0.0, 0.3, 0.2, 0.1, 0.0, 0.1]),
                      (3, 10, 20.7, 51, [0.2, 0.1, 0.4, 0.3, 0.1, 0.0])])
    base = features.build_features(panel, al)
    focal = "1|51|Retail|KG|XOF"
    other_p = (panel["series_id"] != focal) & (panel["month"] == M[3])
    other_a = (al["series_id"] != focal) & (al["month"] == M[3])
    panel2, al2 = panel.copy(), al.copy()
    panel2.loc[other_p, ["price", "usdprice"]] = [9999.0, 0.001]
    al2.loc[other_a, "alps"] = 1.7
    from spikewarn.alps import band
    al2["band"] = band(al2["alps"])
    moved = features.build_features(panel2, al2)
    a = row(base, 1, M[3])[features.FEATURES].to_numpy(dtype=float)
    b = row(moved, 1, M[3])[features.FEATURES].to_numpy(dtype=float)
    np.testing.assert_array_equal(a, b)


def test_single_market_features_are_numeric():
    panel, al = make([(1, 10, 20, 51, [0.1, 0.2, 0.3, 0.1, 0.2, 0.1])])
    f = features.build_features(panel, al)
    for c in features.FEATURES:
        assert pd.api.types.is_numeric_dtype(f[c]), c
