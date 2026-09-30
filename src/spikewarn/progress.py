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

from xgboost.callback import TrainingCallback


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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
        tmp.write_text(json.dumps(self.state, default=str), encoding="utf-8")
        os.replace(tmp, self.path)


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
