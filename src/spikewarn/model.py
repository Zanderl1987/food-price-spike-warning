"""Train XGBoost against baselines, calibrate, and score the test set once.

    .venv/Scripts/python -m spikewarn.model --live --reuse-alps
    # dashboard: http://localhost:8765/

The test split (t >= 2022-01) is evaluated exactly once, at the end. The live
dashboard sees only train/validation metrics until status is "done".
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from spikewarn.features import FEATURES
from spikewarn.progress import LiveCallback, Progress

TRAIN_END = pd.Timestamp("2019-12-01")
VALID_END = pd.Timestamp("2021-12-01")
GRID = [{"max_depth": d, "min_child_weight": w} for d in (4, 6) for w in (1, 20)]
BASE_PARAMS = {
    "n_estimators": 2000, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
    "tree_method": "hist", "eval_metric": ["logloss", "aucpr"], "early_stopping_rounds": 100,
    "n_jobs": -1, "random_state": 7,
}


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "train": df[df["month"] <= TRAIN_END],
        "valid": df[(df["month"] > TRAIN_END) & (df["month"] <= VALID_END)],
        "test": df[df["month"] > VALID_END],
    }


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """'In stress and ALPS rising' first; within each group, higher ALPS ranks higher."""
    flag = (df["band"] == "stress") & (df["alps_chg_1"] > 0)
    return flag.to_numpy(float) * 10 + df["alps_0"].fillna(-10).to_numpy()


def _sorted(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.asarray(y, float)[np.argsort(-np.asarray(s, float), kind="stable")]


def _ap_sorted(ys: np.ndarray, w: np.ndarray) -> float:
    tp = np.cumsum(w * ys)
    total = tp[-1]
    if total <= 0:
        return float("nan")
    cw = np.cumsum(w)
    precision = np.divide(tp, cw, out=np.zeros_like(tp), where=cw > 0)  # cw==0 only before any weight
    return float(np.sum(precision * w * ys) / total)


def _top_sorted(ys: np.ndarray, w: np.ndarray, frac: float) -> float:
    cw = np.cumsum(w)
    k = max(1, int(np.searchsorted(cw, frac * cw[-1], side="right")))
    return float(np.sum((w * ys)[:k]) / cw[k - 1])


def average_precision(y, s) -> float:
    ys = _sorted(y, s)
    return _ap_sorted(ys, np.ones_like(ys))


def precision_at_top(y, s, frac: float = 0.05) -> float:
    ys = _sorted(y, s)
    return _top_sorted(ys, np.ones_like(ys), frac)


def bootstrap_ci(groups, y, s, n: int = 1000, seed: int = 7) -> dict:
    """95% CIs by resampling whole groups (country-months) with replacement."""
    order = np.argsort(-np.asarray(s, float), kind="stable")
    ys = np.asarray(y, float)[order]
    codes = pd.factorize(np.asarray(groups)[order])[0]
    n_groups = codes.max() + 1
    rng = np.random.default_rng(seed)
    aps, tops = [], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[codes].astype(float)
        aps.append(_ap_sorted(ys, w))
        tops.append(_top_sorted(ys, w, 0.05))
    ones = np.ones_like(ys)
    return {
        "ap": {"value": _ap_sorted(ys, ones), "lo": float(np.nanpercentile(aps, 2.5)), "hi": float(np.nanpercentile(aps, 97.5))},
        "top5": {"value": _top_sorted(ys, ones, 0.05), "lo": float(np.nanpercentile(tops, 2.5)), "hi": float(np.nanpercentile(tops, 97.5))},
    }


def _importance(clf: XGBClassifier, top: int = 15) -> list[dict]:
    gain = clf.get_booster().get_score(importance_type="gain")
    total = sum(gain.values()) or 1.0
    ranked = sorted(gain.items(), key=lambda kv: -kv[1])[:top]
    return [{"feature": k, "share": v / total} for k, v in ranked]


def _calibration_bins(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    p = np.asarray(p, float)
    try:
        q = pd.qcut(p, bins, duplicates="drop").codes
    except ValueError:
        q = np.zeros(len(p), int)
    q = np.where(q < 0, 0, q)  # qcut yields NaN codes (-1) when the edges collapse to one value
    g = pd.DataFrame({"p": p, "y": np.asarray(y, float), "q": q}).groupby("q")
    return [{"pred": float(r.p), "obs": float(r.y), "n": int(r.n)}
            for r in g.agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")).itertuples()]


def _logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def train_and_evaluate(df: pd.DataFrame, progress: Progress, grid: list[dict] = GRID,
                       n_boot: int = 1000, base_params: dict = BASE_PARAMS) -> dict:
    parts = split(df)
    X = {k: v[FEATURES] for k, v in parts.items()}
    y = {k: v["label"].to_numpy(int) for k, v in parts.items()}
    progress.set(status="fitting baselines", data={
        **{f"{k} rows": len(v) for k, v in parts.items()},
        **{f"{k} new spikes": int(y[k].sum()) for k in parts},
        **{f"{k} base rate": float(y[k].mean()) for k in parts},
    })
    logistic = _logistic().fit(X["train"], y["train"])
    progress.state["baselines"] = {
        "valid_base_rate": float(y["valid"].mean()),
        "rule_valid_ap": average_precision(y["valid"], rule_score(parts["valid"])),
        "logistic_valid_ap": average_precision(y["valid"], logistic.predict_proba(X["valid"])[:, 1]),
    }
    progress.log("baselines: " + ", ".join(f"{k}={v:.4f}" for k, v in progress.state["baselines"].items()))

    best = None
    for i, params in enumerate(grid):
        progress.state["current"] = {"trial": i, "params": params, "curve": []}
        progress.set(status=f"training trial {i + 1} of {len(grid)}")
        t0 = time.monotonic()
        clf = XGBClassifier(**base_params, **params, callbacks=[LiveCallback(progress)])
        clf.fit(X["train"], y["train"], eval_set=[(X["train"], y["train"]), (X["valid"], y["valid"])], verbose=False)
        ap = average_precision(y["valid"], clf.predict_proba(X["valid"])[:, 1])
        trial = {"params": params, "best_round": int(clf.best_iteration), "valid_ap": ap,
                 "seconds": time.monotonic() - t0, "curve": progress.state["current"]["curve"]}
        progress.state["trials"].append(trial)
        progress.state["current"] = None
        if best is None or ap > best[0]:
            best = (ap, clf, params)
            progress.state["importance"] = _importance(clf)
        progress.log(f"trial {i + 1}: {params} valid AP {ap:.4f} at round {trial['best_round']}")

    _, clf, params = best
    progress.set(status="calibrating")
    raw_valid = clf.predict_proba(X["valid"])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_valid, y["valid"])
    progress.state["calibration"] = _calibration_bins(iso.predict(raw_valid), y["valid"])

    progress.set(status="scoring the test set (once)")
    test = parts["test"]
    groups = test["countryiso3"].astype(str) + "|" + test["month"].dt.strftime("%Y-%m")
    scores = {
        "model": clf.predict_proba(X["test"])[:, 1],
        "rule": rule_score(test),
        "logistic": logistic.predict_proba(X["test"])[:, 1],
        "base rate": np.zeros(len(test)),
    }
    overall = {name: bootstrap_ci(groups, y["test"], s, n=n_boot) for name, s in scores.items()}
    by_year = {}
    for year, idx in test.groupby(test["month"].dt.year).indices.items():
        by_year[int(year)] = {name: {"ap": average_precision(y["test"][idx], s[idx]),
                                      "top5": precision_at_top(y["test"][idx], s[idx])}
                              for name, s in scores.items()}
    report = {
        "best_params": params,
        "best_round": int(clf.best_iteration),
        "baselines_valid": progress.state["baselines"],
        "data": progress.state["data"],
        "test": {"overall": overall, "by_year": by_year},
        "_model": clf,
        "_calibrator": iso,
    }
    progress.state["test"] = report["test"]
    progress.state["status"] = "done"
    progress.save()
    return report


def shuffled_label_ap(df: pd.DataFrame, seed: int = 7) -> tuple[float, float]:
    """Sanity check: with shuffled training labels, validation AP should be about the base rate."""
    parts = split(df)
    y_train = np.random.default_rng(seed).permutation(parts["train"]["label"].to_numpy())
    clf = XGBClassifier(n_estimators=200, max_depth=4, tree_method="hist", random_state=seed)
    clf.fit(parts["train"][FEATURES], y_train)
    y_valid = parts["valid"]["label"].to_numpy()
    return average_precision(y_valid, clf.predict_proba(parts["valid"][FEATURES])[:, 1]), float(y_valid.mean())


def _report_md(report: dict, version: str) -> str:
    lines = [f"# Evaluation — model {version}", "",
             f"Best params: `{report['best_params']}`, best round {report['best_round']}", "",
             "## Test set (scored once), 95% CIs by country-month block bootstrap", "",
             "| scorer | average precision | top-5% precision |", "|---|---|---|"]
    for name, m in report["test"]["overall"].items():
        lines.append(f"| {name} | {m['ap']['value']:.4f} [{m['ap']['lo']:.4f}, {m['ap']['hi']:.4f}] "
                     f"| {m['top5']['value']:.4f} [{m['top5']['lo']:.4f}, {m['top5']['hi']:.4f}] |")
    lines += ["", "## By test year (average precision)", "", "| year | model | rule | logistic | base rate |", "|---|---|---|---|---|"]
    for year, m in report["test"]["by_year"].items():
        lines.append(f"| {year} | " + " | ".join(f"{m[k]['ap']:.4f}" for k in ("model", "rule", "logistic", "base rate")) + " |")
    return "\n".join(lines) + "\n"


def save_model(model_dir: Path, report: dict, version: str) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report["_model"].save_model(model_dir / "model.json")
    iso = report["_calibrator"]
    (model_dir / "calibrator.json").write_text(json.dumps(
        {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}), encoding="utf-8")
    public = {k: v for k, v in report.items() if not k.startswith("_")}
    public["meta"] = {"version": version, "features": FEATURES, "trained": dt.date.today().isoformat()}
    (model_dir / "eval_report.json").write_text(json.dumps(public, indent=2, default=str), encoding="utf-8")
    (model_dir / "eval_report.md").write_text(_report_md(report, version), encoding="utf-8")


def load_model(model_dir: Path) -> tuple[XGBClassifier, Callable[[np.ndarray], np.ndarray], dict]:
    model_dir = Path(model_dir)
    clf = XGBClassifier()
    clf.load_model(model_dir / "model.json")
    cal = json.loads((model_dir / "calibrator.json").read_text(encoding="utf-8"))
    xs, ys = np.array(cal["x"]), np.array(cal["y"])
    meta = json.loads((model_dir / "eval_report.json").read_text(encoding="utf-8"))["meta"]
    return clf, (lambda p: np.interp(p, xs, ys)), meta


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("data/hdx"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--live", action="store_true", help="serve the live dashboard while training")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--reuse-alps", action="store_true", help="load data/alps.parquet instead of recomputing")
    ap.add_argument("--quick", action="store_true", help="one trial, 200 bootstrap resamples (smoke run)")
    args = ap.parse_args()

    from spikewarn.alps import compute_alps
    from spikewarn.fetch import load_panel
    from spikewarn.pipeline import build_dataset, training_rows

    run_dir = args.runs / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    progress = Progress(run_dir, {"grid": GRID[:1] if args.quick else GRID, "base_params": BASE_PARAMS})
    if args.live:
        from spikewarn.dashboard.serve import serve
        serve(args.runs, args.port)
        print(f"Live dashboard: http://localhost:{args.port}/", flush=True)
    progress.set(status="loading data")
    panel = load_panel(args.cache)
    alps_path = args.cache.parent / "alps.parquet"
    if args.reuse_alps and alps_path.exists():
        alps_df = pd.read_parquet(alps_path)
    else:
        progress.set(status="computing ALPS")
        alps_df = compute_alps(panel)
        alps_df.to_parquet(alps_path)
    progress.set(status="building features")
    rows = training_rows(*build_dataset(panel, alps_df))
    progress.log(f"{len(rows):,} labelled rows")
    shuffled, base = shuffled_label_ap(rows)
    progress.log(f"shuffled-label check: valid AP {shuffled:.4f} vs base rate {base:.4f}")
    report = train_and_evaluate(rows, progress, grid=GRID[:1] if args.quick else GRID,
                                n_boot=200 if args.quick else 1000)
    report["shuffled_label_check"] = {"valid_ap": shuffled, "valid_base_rate": base}
    version = f"{dt.date.today():%Y%m%d}-{_git_sha()}"
    save_model(args.models, report, version)
    progress.log(f"saved model {version} to {args.models}")
    if args.live:
        print("Training done; dashboard still up. Ctrl+C to exit.", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
