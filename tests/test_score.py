import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock
from xgboost import XGBClassifier
from sklearn.isotonic import IsotonicRegression

from spikewarn import model, score
from spikewarn.features import FEATURES


def feats_frame():
    months = pd.to_datetime(["2026-06-01", "2026-07-01", "2026-08-01", "2026-03-01"])
    df = pd.DataFrame({
        "series_id": ["a", "a", "b", "c"], "month": months, "countryiso3": "MLI",
        "band": "normal", "market": ["M<1>", "M<1>", "M2", "M3"], "commodity": "Maize",
        "pricetype": "Retail", "latitude": 10.0, "longitude": 20.0,
    })
    for f in FEATURES:
        df[f] = 0.1
    return df


def tiny_model(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    y = (X["alps_0"] > 0.5).astype(int)
    clf = XGBClassifier(n_estimators=10, max_depth=2).fit(X, y)
    iso = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(X)[:, 1], y)
    report = {"best_params": {}, "best_round": 9, "test": {"overall": {}, "by_year": {}},
              "_model": clf, "_calibrator": iso}
    model.save_model(tmp_path, report, version="v1")
    return tmp_path


def test_score_latest_takes_newest_month_per_series_and_drops_stale(tmp_path):
    out = score.score_latest(feats_frame(), tiny_model(tmp_path), pd.Timestamp("2026-08-01"), "2026-09-30")
    assert sorted(out["series_id"]) == ["a", "b"]           # c is 5 months stale
    assert out.set_index("series_id").loc["a", "month"] == pd.Timestamp("2026-07-01")
    assert list(out.columns) == score.LOG_COLUMNS
    assert out["risk"].between(0, 1).all() and out["model_version"].eq("v1").all()


def test_upsert_is_idempotent_and_keeps_existing(tmp_path):
    new = score.score_latest(feats_frame(), tiny_model(tmp_path), pd.Timestamp("2026-08-01"), "first")
    log = score.upsert_log(score.upsert_log(pd.DataFrame(columns=score.LOG_COLUMNS), new), new)
    again = new.assign(scored_at="second")
    log = score.upsert_log(log, again)
    assert len(log) == 2 and log["scored_at"].eq("first").all()


def test_resolve_outcomes_fills_only_closed_windows():
    log = pd.DataFrame({"month": pd.to_datetime(["2026-01-01", "2026-06-01"]), "series_id": ["a", "a"],
                        "model_version": "v1", "outcome": [np.nan, np.nan]})
    labs = pd.DataFrame({"series_id": ["a", "a"], "month": pd.to_datetime(["2026-01-01", "2026-06-01"]),
                         "label": [1.0, np.nan]})
    out = score.resolve_outcomes(log, labs)
    assert out["outcome"].iloc[0] == 1.0 and np.isnan(out["outcome"].iloc[1])


def test_live_scorecard_handles_no_resolved_rows():
    card = score.live_scorecard(pd.DataFrame(columns=score.LOG_COLUMNS))
    assert card == {"resolved": 0, "spikes": 0, "ap": None, "top5": None}


def test_pull_log_returns_empty_when_file_missing(monkeypatch):
    from huggingface_hub.errors import RemoteEntryNotFoundError

    def missing(*a, **k):
        response = Mock()
        response.status_code = 404
        raise RemoteEntryNotFoundError("no file", response=response)

    monkeypatch.setattr(score, "hf_hub_download", missing)
    log = score.pull_log("user/repo", None)
    assert log.empty and list(log.columns) == score.LOG_COLUMNS


def test_pull_log_propagates_offline_error(monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    def offline(*a, **k):
        raise LocalEntryNotFoundError("offline or cache miss")

    monkeypatch.setattr(score, "hf_hub_download", offline)
    with pytest.raises(LocalEntryNotFoundError):
        score.pull_log("user/repo", None)


def test_pull_log_propagates_repo_not_found(monkeypatch):
    from huggingface_hub.errors import RepositoryNotFoundError

    def repo_not_found(*a, **k):
        response = Mock()
        response.status_code = 404
        raise RepositoryNotFoundError("repo not found", response=response)

    monkeypatch.setattr(score, "hf_hub_download", repo_not_found)
    with pytest.raises(RepositoryNotFoundError):
        score.pull_log("user/repo", None)
