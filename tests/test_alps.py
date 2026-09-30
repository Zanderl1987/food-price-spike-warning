import numpy as np
import pandas as pd
import pytest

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


def test_unseen_calendar_month_is_nan():
    """Rank-deficient design: if target month never appears in prior data, skip.

    Use 66 months (2010-01 to 2015-06). Drop all Junes except index 65 (2015-06).
    After dropping indices [5, 17, 29, 41, 53], we have 61 observations with June
    appearing only at the end (new index 60). This passes the 30-of-36 rule (we have
    61 months of prior data within 36 for the last observation), but June never
    appears before it, so the seasonal dummy for June is rank-deficient and we skip.
    """
    m = months(66)
    p = seasonal(66)
    # Drop all Junes except the last one (index 65)
    drop_indices = [i for i in range(66) if (i + 1) % 12 == 6 and i < 65]
    m = m.drop(index=drop_indices).reset_index(drop=True)
    p = p.drop(index=drop_indices).reset_index(drop=True)

    a = alps.alps_for_series(m, p)
    # The last observation is an unseen calendar month; should be NaN
    assert np.isnan(a[-1])
    # But earlier observations (after index 30) should still produce finite values
    assert np.isfinite(a[30:]).any()


def test_non_finite_price_raises():
    """Non-finite prices must raise ValueError immediately."""
    m = months(48)
    p_nan = pd.Series(np.full(48, 50.0))
    p_nan.iloc[10] = np.nan
    with pytest.raises(ValueError, match="prices must be finite"):
        alps.alps_for_series(m, p_nan)

    p_inf = pd.Series(np.full(48, 50.0))
    p_inf.iloc[20] = np.inf
    with pytest.raises(ValueError, match="prices must be finite"):
        alps.alps_for_series(m, p_inf)
