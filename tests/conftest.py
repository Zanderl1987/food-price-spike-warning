import numpy as np
import pandas as pd
import pytest

from spikewarn.features import FEATURES


def synthetic_rows(n_series=80, start="2012-01-01", end="2024-12-01", seed=0):
    """Feature rows with a learnable label: risk rises with alps_0 and nbr_alps_mean."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="MS")
    n = n_series * len(months)
    df = pd.DataFrame({
        "series_id": np.repeat([f"s{i}" for i in range(n_series)], len(months)),
        "month": np.tile(months, n_series),
        "countryiso3": np.repeat([f"C{i % 8}" for i in range(n_series)], len(months)),
    })
    for f in FEATURES:
        df[f] = rng.normal(size=n)
    df["alps_0"] = rng.uniform(-1, 1, n)
    df["band"] = np.where(df["alps_0"] >= 0.25, "stress", "normal")
    logit = -3.2 + 2.0 * df["alps_0"] + 1.5 * df["nbr_alps_mean"]
    df["label"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def rows():
    return synthetic_rows()
