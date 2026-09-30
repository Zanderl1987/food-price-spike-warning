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
