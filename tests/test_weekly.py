import datetime as dt

import numpy as np
import pandas as pd
import pytest

import spikewarn.__main__ as cli
from spikewarn import score
from tests.test_score import tiny_model


def panel(n_months=48):
    rows = []
    months = pd.date_range("2022-09-01", periods=n_months, freq="MS")   # through 2026-08
    rng = np.random.default_rng(0)
    for mid, lat in ((1, 10.0), (2, 10.5)):
        for i, m in enumerate(months):
            rows.append(dict(series_id=f"{mid}|51|Retail|KG|XOF", month=m,
                             price=100 + 0.5 * i + 10 * np.sin(i / 1.9) + rng.normal(0, 1),
                             usdprice=0.2, countryiso3="MLI", market=f"M{mid}", latitude=lat, longitude=20.0,
                             category="cereals and tubers", commodity="Maize", market_id=mid,
                             commodity_id=51, pricetype="Retail", unit="KG", currency="XOF"))
    return pd.DataFrame(rows)


def test_freshness_guard():
    cli.check_freshness(pd.Timestamp("2026-08-01"), dt.date(2026, 9, 30))
    with pytest.raises(cli.StaleDataError):
        cli.check_freshness(pd.Timestamp("2026-05-01"), dt.date(2026, 9, 30))


def test_weekly_end_to_end_is_idempotent(tmp_path, monkeypatch):
    models = tiny_model(tmp_path / "models")
    store = {}
    monkeypatch.setattr(cli, "load_panel", lambda cache, refresh_years=None: panel())
    monkeypatch.setattr(cli, "pull_log", lambda repo, token: store.get("log", pd.DataFrame(columns=score.LOG_COLUMNS)))
    monkeypatch.setattr(cli, "push_log", lambda log, repo, token, workdir: store.__setitem__("log", log))
    for _ in range(2):
        cli.weekly(tmp_path / "hdx", models, tmp_path / "site", "user/repo", "tok", dt.date(2026, 9, 30))
    assert len(store["log"]) == store["log"]["series_id"].nunique() > 0
    assert (tmp_path / "site" / "index.html").exists()


def test_weekly_publishes_nothing_when_stale(tmp_path, monkeypatch):
    models = tiny_model(tmp_path / "models")
    pushed = []
    monkeypatch.setattr(cli, "load_panel", lambda cache, refresh_years=None: panel(40))   # through 2025-12
    monkeypatch.setattr(cli, "pull_log", lambda repo, token: pd.DataFrame(columns=score.LOG_COLUMNS))
    monkeypatch.setattr(cli, "push_log", lambda *a, **k: pushed.append(1))
    with pytest.raises(cli.StaleDataError):
        cli.weekly(tmp_path / "hdx", models, tmp_path / "site", "user/repo", "tok", dt.date(2026, 9, 30))
    assert not pushed and not (tmp_path / "site").exists()


def test_weekly_does_not_push_when_site_build_fails(tmp_path, monkeypatch):
    models = tiny_model(tmp_path / "models")
    pushed = []

    def boom(*a, **k):
        raise RuntimeError("site build failed")

    monkeypatch.setattr(cli, "load_panel", lambda cache, refresh_years=None: panel())
    monkeypatch.setattr(cli, "pull_log", lambda repo, token: pd.DataFrame(columns=score.LOG_COLUMNS))
    monkeypatch.setattr(cli, "push_log", lambda *a, **k: pushed.append(1))
    monkeypatch.setattr(cli, "build_site", boom)
    with pytest.raises(RuntimeError, match="site build failed"):
        cli.weekly(tmp_path / "hdx", models, tmp_path / "site", "user/repo", "tok", dt.date(2026, 9, 30))
    assert not pushed
