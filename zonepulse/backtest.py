"""Rolling-origin (expanding window) evaluation.

For a fold month M the model is trained on every row whose *target hour* lies before M, then predicts M.
The tuning fold is used to pick hyper-parameters and to calibrate the interval of the first test fold; the
other folds make up the headline results. Each test fold is calibrated on the previous fold's
out-of-sample residuals, so no interval ever sees the data it is evaluated on.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from . import features, metrics, settings, store
from .model import DemandModel


def month_bounds(month: str):
    start = pd.Timestamp(month + "-01")
    return start, start + pd.offsets.MonthBegin(1)


def fit_predict_fold(df: pd.DataFrame, month: str, cfg_model: dict):
    start, end = month_bounds(month)
    train = df[df["target_hour"] < start]
    test = df[(df["target_hour"] >= start) & (df["target_hour"] < end)].copy()
    model = DemandModel(cfg_model).fit(train)
    test["pred"] = model.predict(test)
    return model, test, len(train)


def tune(con, cfg: dict, horizon: int = 1) -> dict:
    """Picks the objective and tree size on the tuning fold only (horizon 1)."""
    df = features.build(con, horizon)
    month = cfg["evaluation"]["tuning_month"]
    grid = [
        {"objective": "poisson", "num_leaves": 63},
        {"objective": "poisson", "num_leaves": 127},
        {"objective": "l2_log", "num_leaves": 63},
        {"objective": "regression_l1", "num_leaves": 63},
    ]
    rows = []
    for g in grid:
        t0 = time.time()
        _, test, _ = fit_predict_fold(df, month, {**cfg["model"], **g})
        rows.append({**g, "mae": metrics.mae(test["target"], test["pred"]),
                     "wape": metrics.wape(test["target"], test["pred"]),
                     "seconds": round(time.time() - t0, 1)})
        print("tune", rows[-1], flush=True)
    best = min(rows, key=lambda r: r["wape"])
    out = {"tuning_month": month, "horizon": horizon, "candidates": rows,
           "selected": {k: best[k] for k in ("objective", "num_leaves")}}
    (settings.artifacts_dir(cfg) / "tuning.json").write_text(json.dumps(out, indent=2))
    return out


def add_intervals(allp: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Adds `lo`/`hi`: every fold is calibrated on the previous fold's out-of-sample errors (the first fold gets none)."""
    level = cfg["evaluation"]["interval_level"]
    allp = allp.drop(columns=[c for c in ("lo", "hi") if c in allp], errors="ignore").copy()
    allp["lo"], allp["hi"] = np.nan, np.nan
    folds = [cfg["evaluation"]["tuning_month"]] + list(cfg["evaluation"]["test_months"])
    for h in allp["horizon"].unique():
        for prev_m, month in zip(folds[:-1], folds[1:]):
            prev = allp[(allp["horizon"] == h) & (allp["fold"] == prev_m)]
            idx = allp.index[(allp["horizon"] == h) & (allp["fold"] == month)]
            fit = (prev["target_hour"].dt.day % 2 == 1).to_numpy()  # scale on odd days, quantile on even days
            cal = metrics.conformal_fit(prev["target"], prev["pred"], prev["zone_id"], fit, level)
            lo, hi = metrics.interval(allp.loc[idx, "pred"], allp.loc[idx, "zone_id"], cal)
            allp.loc[idx, "lo"], allp.loc[idx, "hi"] = lo, hi
    return allp


def merge_interval_summary(summary: pd.DataFrame, allp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, fold), g in allp.dropna(subset=["lo"]).groupby(["horizon", "fold"], observed=True):
        rows.append({"horizon": int(h), "fold": fold, "coverage": metrics.coverage(g["target"], g["lo"], g["hi"]),
                     "interval_width": float((g["hi"] - g["lo"]).mean())})
    summary = summary.drop(columns=[c for c in ("coverage", "interval_width") if c in summary])
    return summary.merge(pd.DataFrame(rows), on=["horizon", "fold"], how="left")


def recalibrate(cfg: dict | None = None) -> pd.DataFrame:
    """Recomputes the intervals (e.g. after changing `interval_level`) from the stored predictions, without retraining."""
    cfg = cfg or settings.load()
    art = settings.artifacts_dir(cfg)
    allp = save_predictions(add_intervals(pd.read_parquet(art / "backtest_predictions.parquet"), cfg),
                            art / "backtest_predictions.parquet")
    res = merge_interval_summary(pd.read_csv(art / "backtest_summary.csv"), allp)
    res.to_csv(art / "backtest_summary.csv", index=False)
    return res


def save_predictions(allp: pd.DataFrame, path) -> pd.DataFrame:
    """Writes the stored forecasts compactly: forecasts rounded to 0.1 trip, counts as integers, sorted for compression."""
    allp = allp.copy()
    for c in ("pred", "lo", "hi", "base_4w"):
        allp[c] = allp[c].round(1).astype("float32")
    for c in ("target", "base_1w"):
        allp[c] = allp[c].astype("int32")
    allp["zone_id"] = allp["zone_id"].astype("int16")
    allp["borough"] = allp["borough"].astype("category")
    allp["horizon"] = allp["horizon"].astype("int8")
    allp = allp.sort_values(["horizon", "zone_id", "target_hour"]).reset_index(drop=True)
    allp.to_parquet(path, compression="zstd", compression_level=15, index=False)
    return allp


def run(cfg: dict | None = None, save_models: bool = True) -> dict:
    cfg = cfg or settings.load()
    art = settings.artifacts_dir(cfg)
    tuned = art / "tuning.json"
    if tuned.exists():  # hyper-parameters picked on the tuning fold
        cfg = {**cfg, "model": {**cfg["model"], **json.loads(tuned.read_text())["selected"]}}
    con = store.connect(cfg, threads=cfg["model"]["n_jobs"])
    ev = cfg["evaluation"]
    level, k = ev["interval_level"], ev["hotspot_k"]
    folds = [ev["tuning_month"]] + list(ev["test_months"])

    summary, preds, importances = [], [], {}
    for h in cfg["horizons"]:
        df = features.build(con, h)
        for month in folds:
            t0 = time.time()
            model, test, n_train = fit_predict_fold(df, month, cfg["model"])
            test["horizon"] = h
            test["fold"] = month
            row = {
                "horizon": h, "fold": month, "role": "tuning" if month == ev["tuning_month"] else "test",
                "train_rows": n_train, "test_rows": len(test),
                "mae_model": metrics.mae(test["target"], test["pred"]),
                "wape_model": metrics.wape(test["target"], test["pred"]),
                "bias_model": metrics.bias(test["target"], test["pred"]),
                "hotspot_model": metrics.hotspot_precision(test, "pred", k),
                "seconds": round(time.time() - t0, 1),
            }
            for name, col in features.BASELINES.items():
                row[f"mae_{name}"] = metrics.mae(test["target"], test[col])
                row[f"wape_{name}"] = metrics.wape(test["target"], test[col])
                row[f"hotspot_{name}"] = metrics.hotspot_precision(test, col, k)
            err_m = np.abs(test["target"] - test["pred"]).to_numpy()
            err_b = np.abs(test["target"] - test["base_4w"]).to_numpy()
            d, ci = metrics.block_bootstrap_diff(test["target_hour"].dt.date, err_m, err_b)
            row["mae_diff_vs_4w"], row["mae_diff_lo"], row["mae_diff_hi"] = d, ci[0], ci[1]
            summary.append(row)
            print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()}, flush=True)
            keep = ["target_hour", "zone_id", "borough", "horizon", "fold", "target", "pred", "base_1w", "base_4w"]
            preds.append(test[keep])
            importances[h] = model.importance()  # last fold's model
        if save_models:
            joblib.dump(model, art / f"model_h{h}.joblib", compress=3)

    allp = save_predictions(add_intervals(pd.concat(preds, ignore_index=True), cfg), art / "backtest_predictions.parquet")
    res = merge_interval_summary(pd.DataFrame(summary), allp)
    res.to_csv(art / "backtest_summary.csv", index=False)
    pd.DataFrame(importances).to_csv(art / "feature_importance.csv")
    return {"summary": res}
