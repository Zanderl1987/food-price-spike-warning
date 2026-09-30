import copy

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from spikewarn import model
from spikewarn.progress import Progress

TINY_GRID = [{"max_depth": 3, "min_child_weight": 1}]
TINY_PARAMS = {**model.BASE_PARAMS, "n_estimators": 60, "early_stopping_rounds": 20}


def test_split_boundaries(rows):
    parts = model.split(rows)
    assert parts["train"]["month"].max() == pd.Timestamp("2019-12-01")
    assert parts["valid"]["month"].min() == pd.Timestamp("2020-01-01")
    assert parts["valid"]["month"].max() == pd.Timestamp("2021-12-01")
    assert parts["test"]["month"].min() == pd.Timestamp("2022-01-01")


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=500) < 0.2).astype(int)
    s = rng.normal(size=500) + y
    assert np.isclose(model.average_precision(y, s), average_precision_score(y, s))


def test_precision_at_top():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0] * 10)
    s = np.arange(100)[::-1].astype(float)   # rows in given order, first ranked highest
    assert model.precision_at_top(y, s, frac=0.1) == 0.2


def test_bootstrap_ci_brackets_point_estimate(rows):
    y = rows["label"].to_numpy()
    s = rows["alps_0"].to_numpy()
    groups = rows["countryiso3"] + rows["month"].dt.strftime("%Y-%m")
    out = model.bootstrap_ci(groups, y, s, n=200)
    for m in ("ap", "top5"):
        assert out[m]["lo"] <= out[m]["value"] <= out[m]["hi"]
        assert out[m]["lo"] < out[m]["hi"]


def test_train_and_evaluate_beats_base_rate_and_hides_test(rows, tmp_path, monkeypatch):
    snapshots = []
    real_save = Progress.save

    def spy(self, throttle=False):
        snapshots.append(copy.deepcopy({"status": self.state["status"], "test": self.state["test"], "data": self.state["data"]}))
        return real_save(self, throttle)

    monkeypatch.setattr(Progress, "save", spy)
    p = Progress(tmp_path / "r", {})
    report = model.train_and_evaluate(rows, p, grid=TINY_GRID, n_boot=50, base_params=TINY_PARAMS)
    overall = report["test"]["overall"]
    assert overall["model"]["ap"]["value"] > 2 * overall["base rate"]["ap"]["value"]
    assert set(overall) == {"model", "rule", "logistic", "base rate"}
    assert all(s["test"] is None for s in snapshots if s["status"] != "done")
    assert snapshots[-1]["status"] == "done" and snapshots[-1]["test"] is not None
    assert all(not any(str(k).startswith("test") for k in s["data"]) for s in snapshots if s["status"] != "done")
    assert "model_minus_rule_ap" in report["test"]["paired"] and report["test"]["brier"] >= 0 and report["test"]["calibration"]
    assert len(p.state["trials"]) == 1 and p.state["calibration"]


def test_shuffled_labels_score_about_base_rate(rows):
    ap, base = model.shuffled_label_ap(rows)
    assert 0.5 * base < ap < 1.6 * base


def test_save_load_round_trip(rows, tmp_path):
    p = Progress(tmp_path / "r", {})
    report = model.train_and_evaluate(rows, p, grid=TINY_GRID, n_boot=20, base_params=TINY_PARAMS)
    model.save_model(tmp_path / "m", report, version="test-v")
    clf, calibrate, meta = model.load_model(tmp_path / "m")
    X = rows[model.FEATURES].head(50)
    before = report["_calibrator"].predict(report["_model"].predict_proba(X)[:, 1])
    after = calibrate(clf.predict_proba(X)[:, 1])
    np.testing.assert_allclose(before, after, atol=1e-6)
    assert meta["version"] == "test-v" and meta["features"] == model.FEATURES
    assert (tmp_path / "m" / "eval_report.md").read_text(encoding="utf-8").startswith("# Evaluation")


def test_calibration_bins_survive_few_unique_values():
    y = np.array([0, 1, 0, 1, 0, 0])
    for p in (np.full(6, 0.3), np.array([0.1, 0.1, 0.1, 0.4, 0.4, 0.4])):
        bins = model._calibration_bins(p, y)
        assert 1 <= len(bins) <= 2
        assert sum(b["n"] for b in bins) == 6


def test_average_precision_matches_sklearn_with_ties():
    rng = np.random.default_rng(2)
    y = (rng.uniform(size=600) < 0.15).astype(int)
    s = np.round(rng.normal(size=600) + y, 0)
    assert len(np.unique(s)) < 12
    assert np.isclose(model.average_precision(y, s), average_precision_score(y, s))


def test_all_tied_scores_give_prevalence_regardless_of_order():
    rng = np.random.default_rng(3)
    y = (rng.uniform(size=400) < 0.1).astype(int)
    zeros = np.zeros(400)
    for yy in (y, np.sort(y)[::-1], np.sort(y), rng.permutation(y)):
        assert np.isclose(model.average_precision(yy, zeros), yy.mean())
        assert np.isclose(model.precision_at_top(yy, zeros), yy.mean())


def test_bootstrap_all_zero_scorer_value_is_prevalence(rows):
    y = rows["label"].to_numpy()
    groups = rows["countryiso3"] + "|" + rows["month"].dt.year.astype(str)
    out = model.bootstrap_ci(groups, y, np.zeros(len(y)), n=50)
    assert np.isclose(out["ap"]["value"], y.mean())
    assert np.isclose(out["top5"]["value"], y.mean())


def test_paired_difference_ci(rows):
    y = rows["label"].to_numpy()
    groups = (rows["countryiso3"] + "|" + rows["month"].dt.year.astype(str)).to_numpy()
    a, b = rows["alps_0"].to_numpy(), rows["nbr_alps_mean"].to_numpy()
    _, paired = model.bootstrap_paired(groups, y, {"model": a, "rule": b}, n=200)
    d = paired["model_minus_rule_ap"]
    assert d["lo"] <= d["value"] <= d["hi"] and d["lo"] < d["hi"]
    same = model.bootstrap_paired(groups, y, {"model": a, "rule": a}, n=50)[1]["model_minus_rule_ap"]
    assert same == {"value": 0.0, "lo": 0.0, "hi": 0.0}


def test_save_model_with_minimal_report(rows, tmp_path):
    from sklearn.isotonic import IsotonicRegression
    from xgboost import XGBClassifier
    clf = XGBClassifier(n_estimators=3).fit(rows[model.FEATURES], rows["label"])
    iso = IsotonicRegression(out_of_bounds="clip").fit([0.1, 0.5, 0.9], [0, 0, 1])
    report = {"best_params": {}, "best_round": 9, "test": {"overall": {}, "by_year": {}},
              "_model": clf, "_calibrator": iso}
    model.save_model(tmp_path / "m", report, version="v")
    assert (tmp_path / "m" / "eval_report.md").read_text(encoding="utf-8").startswith("# Evaluation")
