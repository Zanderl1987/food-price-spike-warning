import json
import threading

import numpy as np
import pytest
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


def test_save_throttled_with_reader_holding_file_forever(tmp_path):
    """Test A: Throttled save with reader that never releases."""
    p = Progress(tmp_path / "r", {})
    path = tmp_path / "r" / "progress.json"
    tmp = path.with_suffix(".tmp")

    # Bypass throttle check so we actually reach os.replace
    p._last = 0.0
    p.state["status"] = "changed"

    with open(path, "rb"):
        # Reader holds file open; throttled save should not raise
        p.save(throttle=True)

    # .tmp file should exist (os.replace was attempted but failed)
    assert tmp.exists(), "Retry logic reached os.replace"

    # File should still be valid JSON after reader releases
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    # Status should NOT be changed (save failed, retried, then skipped silently)
    assert on_disk["status"] != "changed"


def test_save_unthrottled_with_reader_releasing_mid_retry(tmp_path):
    """Test B: Unthrottled save with reader that releases mid-retry."""
    p = Progress(tmp_path / "r", {})
    path = tmp_path / "r" / "progress.json"

    # Bypass throttle check
    p._last = 0.0
    p.state["status"] = "after"

    # Open file and schedule close after 0.2 s (2 retries at 50ms each)
    f = open(path, "rb")
    timer = threading.Timer(0.2, f.close)
    timer.start()

    try:
        # Unthrottled save should succeed when reader eventually releases
        p.set(status="after")

        # Verify on-disk state is updated
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk["status"] == "after"
    finally:
        timer.cancel()
        if not f.closed:
            f.close()


def test_save_unthrottled_with_reader_holding_file_forever(tmp_path):
    """Test C: Unthrottled save with reader that never releases raises after retries."""
    p = Progress(tmp_path / "r", {})
    path = tmp_path / "r" / "progress.json"

    # Bypass throttle check
    p._last = 0.0

    with open(path, "rb"):
        # Unthrottled save should raise PermissionError after exhausting retries
        with pytest.raises(PermissionError):
            p.save(throttle=False)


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
    with pytest.raises(TypeError):
        p.save()
