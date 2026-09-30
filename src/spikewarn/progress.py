"""Training run state as JSON, polled by the live dashboard.

The file is replaced atomically (write .tmp, then os.replace) so the page never
reads half a file. ``save(throttle=True)`` writes at most every 0.5 s. Same
pattern as ShippingDataPipeline's src/ml/*/train.py.
"""
from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from xgboost.callback import TrainingCallback


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clean(obj: Any) -> Any:
    """Recursively clean state for JSON serialization.

    - Converts numpy scalars with .item()
    - Converts numpy arrays with .tolist()
    - Turns NaN/±inf floats to None
    - Leaves str, int, bool, None unchanged
    - Raises TypeError for unrecognized types
    """
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(item) for item in obj]
    raise TypeError(f"Cannot serialize {type(obj).__name__}")


class Progress:
    def __init__(self, run_dir: Path, config: dict) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "progress.json"
        self._last = 0.0
        self.state: dict[str, Any] = {
            "status": "starting", "started": _now(), "updated": None,
            "config": config, "data": {}, "baselines": {}, "trials": [],
            "current": None, "importance": [], "calibration": None, "test": None, "log": [],
        }
        (run_dir.parent / "latest.txt").write_text(run_dir.name, encoding="utf-8")
        self.save()

    def log(self, msg: str) -> None:
        stamp = datetime.now(UTC).strftime("%H:%M:%S")
        print(f"[{stamp}] {msg}", flush=True)
        self.state["log"] = [*self.state["log"], f"{stamp} {msg}"][-300:]
        self.save()

    def set(self, **fields: Any) -> None:
        self.state.update(fields)
        self.save()

    def save(self, throttle: bool = False) -> None:
        if throttle and time.monotonic() - self._last < 0.5:
            return
        self._last = time.monotonic()
        self.state["updated"] = _now()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_clean(self.state), allow_nan=False), encoding="utf-8")

        # Retry os.replace up to 20 times on PermissionError (Windows reader holding file)
        for attempt in range(20):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                if attempt == 19:
                    # All 20 retries exhausted
                    if throttle:
                        return  # Throttled save: skip silently; next save will overwrite
                    else:
                        raise  # Unthrottled save: re-raise
                time.sleep(0.05)


class LiveCallback(TrainingCallback):
    """Push per-round train/validation metrics into ``progress.state['current']``."""

    def __init__(self, progress: Progress) -> None:
        super().__init__()
        self.progress = progress

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        train, valid = evals_log["validation_0"], evals_log["validation_1"]
        cur = self.progress.state["current"]
        point = {
            "round": epoch,
            "train_logloss": float(train["logloss"][-1]),
            "valid_logloss": float(valid["logloss"][-1]),
            "valid_ap": float(valid["aucpr"][-1]),
        }
        cur["curve"].append(point)
        if point["valid_ap"] > cur.get("best_ap", float("-inf")):
            cur["best_ap"], cur["best_round"] = point["valid_ap"], epoch
        self.progress.save(throttle=True)
        return False

    def after_training(self, model):
        """Ensure final curve state is written to disk."""
        self.progress.save()
        return model
