import numpy as np
import pandas as pd

from spikewarn import alps


def months(n, start="2010-01-01"):
    return pd.Series(pd.date_range(start, periods=n, freq="MS"))


def seasonal(n, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    return pd.Series(100 + 0.5 * k + 10 * np.sin(2 * np.pi * k / 12) + rng.normal(0, 1, n))


def test_band_thresholds():
    b = alps.band(pd.Series([-1, 0.24, 0.25, 0.99, 1.0, 1.99, 2.0, np.nan]))
    assert list(b) == ["normal", "normal", "stress", "stress", "alert", "alert", "crisis", None]


def test_seasonal_series_is_normal_and_spike_is_crisis():
    p = seasonal(60)
    p[50] += 15
    a = alps.alps_for_series(months(60), p)
    assert np.isnan(a[:30]).all()
    assert a[50] > 2
    assert np.nanmedian(np.abs(np.delete(a[36:], 50 - 36))) < 1.5


def test_needs_30_of_prior_36_months():
    m = months(60).drop(index=range(20, 30)).reset_index(drop=True)   # 10-month gap
    p = seasonal(60).drop(index=range(20, 30)).reset_index(drop=True)
    a = alps.alps_for_series(m, p)
    # month 40 (index 30 after drop) sees only 26 of its prior 36 months
    assert np.isnan(a[30])


def test_hindsight_invariance():
    p = seasonal(72, seed=3)
    short = alps.alps_for_series(months(60), p[:60])
    long = alps.alps_for_series(months(72), p)
    np.testing.assert_array_equal(short, long[:60])


def test_flat_series_gives_nan_not_inf():
    a = alps.alps_for_series(months(48), pd.Series(np.full(48, 50.0)))
    assert not np.isinf(a).any()
    assert np.isnan(a).all()


def test_hyperinflation_stays_finite():
    p = pd.Series(10 * 1.08 ** np.arange(72))
    a = alps.alps_for_series(months(72), p)
    assert np.isfinite(a[36:]).all()


def test_compute_alps_frame():
    panel = pd.DataFrame({"series_id": "s1", "month": months(48), "price": seasonal(48)})
    out = alps.compute_alps(panel)
    assert list(out.columns) == ["series_id", "month", "alps", "band"]
    assert len(out) == 48
    assert out["band"].iloc[40] in alps.BANDS
