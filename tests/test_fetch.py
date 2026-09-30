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
