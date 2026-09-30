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


def test_per_series_cutoff_keeps_lagging_country_window_open():
    lead = frame(["normal"] * 6, sid="a")                          # country A: data through 2020-06
    lag = frame(["normal"] * 4, sid="b")                           # country B: data through 2020-04
    df = pd.concat([lead, lag], ignore_index=True)
    cutoff = pd.Series({"a": pd.Timestamp("2020-06-01"), "b": pd.Timestamp("2020-04-01")})
    out = labels.new_spike_labels(df, cutoff).set_index(["series_id", "month"])["label"]
    t = pd.Timestamp("2020-02-01")                                 # t+3 = 2020-05
    assert np.isnan(out[("b", t)])                                 # beyond B's last month
    assert out[("a", t)] == 0.0
    glob = labels.new_spike_labels(df, pd.Timestamp("2020-06-01")).set_index(["series_id", "month"])["label"]
    assert glob[("b", t)] == 0.0                                   # the global rule would close it


def test_series_missing_from_cutoff_stays_unlabelled():
    df = frame(["normal"] * 6, sid="z")
    out = labels.new_spike_labels(df, pd.Series({"other": pd.Timestamp("2020-06-01")}))
    assert out["label"].isna().all()
