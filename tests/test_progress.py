import json

import numpy as np
from xgboost import XGBClassifier

from spikewarn.progress import LiveCallback, Progress


def test_progress_writes_json_and_latest_pointer(tmp_path):
    p = Progress(tmp_path / "run1", {"a": 1})
    p.set(status="training")
    state = json.loads((tmp_path / "run1" / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "training" and state["config"] == {"a": 1}
    assert state["test"] is None
    assert (tmp_path / "latest.txt").read_text(encoding="utf-8").strip() == "run1"


def test_log_is_capped(tmp_path):
    p = Progress(tmp_path / "r", {})
    for i in range(350):
        p.log(f"line {i}")
    assert len(p.state["log"]) == 300 and p.state["log"][-1].endswith("line 349")


def test_throttle_skips_rapid_writes(tmp_path):
    p = Progress(tmp_path / "r", {})
    p.save()
    p.state["status"] = "changed"
    p.save(throttle=True)
    on_disk = json.loads((tmp_path / "r" / "progress.json").read_text(encoding="utf-8"))
    assert on_disk["status"] != "changed"


def test_live_callback_records_every_round(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.normal(0, 0.5, 400) > 1).astype(int)
    p = Progress(tmp_path / "r", {})
    p.state["current"] = {"trial": 0, "params": {}, "curve": []}
    clf = XGBClassifier(n_estimators=15, max_depth=2, eval_metric=["logloss", "aucpr"],
                        callbacks=[LiveCallback(p)])
    clf.fit(X[:300], y[:300], eval_set=[(X[:300], y[:300]), (X[300:], y[300:])], verbose=False)
    curve = p.state["current"]["curve"]
    assert [r["round"] for r in curve] == list(range(15))
    assert set(curve[0]) == {"round", "train_logloss", "valid_logloss", "valid_ap"}
    assert p.state["current"]["best_ap"] == max(r["valid_ap"] for r in curve)


def test_save_survives_reader_holding_file(tmp_path):
    p = Progress(tmp_path / "r", {})
    path = tmp_path / "r" / "progress.json"
    with open(path, "rb") as f:
        p.save(throttle=True)
    # Should not raise; throttled save skips silently on PermissionError


def test_live_callback_writes_final_curve_on_disk(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.normal(0, 0.5, 400) > 1).astype(int)
    p = Progress(tmp_path / "r", {})
    p.state["current"] = {"trial": 0, "params": {}, "curve": []}
    clf = XGBClassifier(n_estimators=15, max_depth=2, eval_metric=["logloss", "aucpr"],
                        callbacks=[LiveCallback(p)])
    clf.fit(X[:300], y[:300], eval_set=[(X[:300], y[:300]), (X[300:], y[300:])], verbose=False)
    # Read from disk, not in-memory state
    on_disk_state = json.loads((tmp_path / "r" / "progress.json").read_text(encoding="utf-8"))
    assert len(on_disk_state["current"]["curve"]) == 15


def test_json_serializes_numpy_types(tmp_path):
    p = Progress(tmp_path / "r", {})
    p.state["data"] = {
        "float32": np.float32(0.5),
        "int64": np.int64(3),
        "nan": float("nan"),
        "inf": float("inf"),
        "neginf": float("-inf"),
    }
    p.save()
    on_disk = json.loads((tmp_path / "r" / "progress.json").read_text(encoding="utf-8"))
    assert on_disk["data"]["float32"] == 0.5
    assert on_disk["data"]["int64"] == 3
    assert on_disk["data"]["nan"] is None
    assert on_disk["data"]["inf"] is None
    assert on_disk["data"]["neginf"] is None


def test_json_serialization_rejects_arbitrary_objects(tmp_path):
    p = Progress(tmp_path / "r", {})
    p.state["bad"] = object()
    try:
        p.save()
        assert False, "Should raise TypeError"
    except TypeError:
        pass  # expected
