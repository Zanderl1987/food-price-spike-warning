"""Score the latest month with the frozen model; keep a prediction log that grades itself.

The log's key is (month, series_id, model_version). Upserts keep the existing row,
so re-runs and no-new-data weeks change nothing. Outcomes are filled in once each
row's 3-month window has closed.

Note: pull_log only returns an empty log if the file truly doesn't exist in the remote repo
(RemoteEntryNotFoundError). Offline errors (LocalEntryNotFoundError) and auth failures
(RepositoryNotFoundError) propagate to prevent silent data loss.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError

from spikewarn.features import FEATURES
from spikewarn.model import average_precision, load_model, precision_at_top

LOG_FILE = "predictions.parquet"
LOG_KEY = ["month", "series_id", "model_version"]
LOG_COLUMNS = [
    "month", "series_id", "model_version", "risk", "countryiso3", "market", "commodity",
    "pricetype", "alps_0", "band", "latitude", "longitude", "scored_at", "outcome",
]
MAX_STALE_MONTHS = 2


def score_latest(feats: pd.DataFrame, model_dir: Path, latest_month: pd.Timestamp, scored_at: str) -> pd.DataFrame:
    fresh = feats[feats["month"] >= latest_month - pd.DateOffset(months=MAX_STALE_MONTHS)]
    rows = fresh.sort_values("month").groupby("series_id").tail(1).copy()
    clf, calibrate, meta = load_model(model_dir)
    rows["risk"] = calibrate(clf.predict_proba(rows[FEATURES])[:, 1]) if len(rows) else []
    rows["model_version"] = meta["version"]
    rows["scored_at"] = scored_at
    rows["outcome"] = np.nan
    return rows[LOG_COLUMNS].reset_index(drop=True)


def upsert_log(log: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    frames = [f for f in (log, new) if len(f)]
    if not frames:
        return pd.DataFrame(columns=LOG_COLUMNS)
    combined = pd.concat(frames, ignore_index=True)
    combined["month"] = pd.to_datetime(combined["month"])
    return combined.drop_duplicates(LOG_KEY, keep="first").reset_index(drop=True)[LOG_COLUMNS]


def resolve_outcomes(log: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame:
    known = labs.dropna(subset=["label"])[["series_id", "month", "label"]]
    out = log.merge(known, on=["series_id", "month"], how="left")
    out["outcome"] = out["outcome"].astype(float).fillna(out["label"])
    return out.drop(columns="label")


def live_scorecard(log: pd.DataFrame) -> dict:
    resolved = log.dropna(subset=["outcome"])
    y = resolved["outcome"].to_numpy(int)
    spikes = int(y.sum())
    if spikes == 0:
        return {"resolved": len(resolved), "spikes": 0, "ap": None, "top5": None}
    s = resolved["risk"].to_numpy(float)
    return {"resolved": len(resolved), "spikes": spikes,
            "ap": average_precision(y, s), "top5": precision_at_top(y, s)}


def pull_log(repo_id: str, token: str | None) -> pd.DataFrame:
    try:
        path = hf_hub_download(repo_id, LOG_FILE, repo_type="dataset", token=token)
    except RemoteEntryNotFoundError:
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_parquet(path)


def push_log(log: pd.DataFrame, repo_id: str, token: str, workdir: Path) -> None:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / LOG_FILE
    log.to_parquet(path, index=False)
    HfApi(token=token).upload_file(path_or_fileobj=str(path), path_in_repo=LOG_FILE,
                                   repo_id=repo_id, repo_type="dataset",
                                   commit_message="Weekly prediction log update")
