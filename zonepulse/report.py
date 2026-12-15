"""Pooled headline results over the test folds, computed from the stored backtest predictions."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import features, metrics, settings

MODELS = {"LightGBM": "pred", "4-week mean": "base_4w", "Seasonal naive (1 week)": "base_1w"}


def load_predictions(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or settings.load()
    return pd.read_parquet(settings.artifacts_dir(cfg) / "backtest_predictions.parquet")


def test_folds(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return preds[preds["fold"].isin(cfg["evaluation"]["test_months"])]


def headline(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """One row per horizon x model: MAE, WAPE, bias, hotspot hit-rate (pooled over the test folds)."""
    cfg = cfg or settings.load()
    k = cfg["evaluation"]["hotspot_k"]
    t = test_folds(preds, cfg)
    rows = []
    for h, g in t.groupby("horizon", observed=True):
        for name, col in MODELS.items():
            rows.append({
                "horizon": int(h), "model": name, "zone_hours": len(g),
                "mae": metrics.mae(g["target"], g[col]), "wape": metrics.wape(g["target"], g[col]),
                "bias": metrics.bias(g["target"], g[col]),
                "hotspot_at_k": metrics.hotspot_precision(g.assign(target=g["target"]), col, k),
            })
    return pd.DataFrame(rows)


def improvement(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """MAE of LightGBM against each baseline with a day-block bootstrap interval."""
    cfg = cfg or settings.load()
    t = test_folds(preds, cfg)
    rows = []
    for h, g in t.groupby("horizon", observed=True):
        e_m = np.abs(g["target"] - g["pred"]).to_numpy()
        for name, col in (("4-week mean", "base_4w"), ("Seasonal naive (1 week)", "base_1w")):
            e_b = np.abs(g["target"] - g[col]).to_numpy()
            d, (lo, hi) = metrics.block_bootstrap_diff(g["target_hour"].dt.date, e_m, e_b)
            rows.append({"horizon": int(h), "baseline": name, "mae_diff": d, "ci_lo": lo, "ci_hi": hi,
                         "mae_change_pct": 100 * d / e_b.mean()})
    return pd.DataFrame(rows)


def intervals(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or settings.load()
    t = test_folds(preds, cfg)
    rows = []
    for (h, fold), g in t.groupby(["horizon", "fold"], observed=True):
        rows.append({"horizon": int(h), "fold": fold, "coverage": metrics.coverage(g["target"], g["lo"], g["hi"]),
                     "mean_width": float((g["hi"] - g["lo"]).mean())})
    return pd.DataFrame(rows)


def interval_by_size(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Coverage of the interval inside buckets of the forecast value (busy zones must not be under-covered)."""
    cfg = cfg or settings.load()
    t = test_folds(preds, cfg)
    labels = ["<1", "1-3", "3-10", "10-30", "30-100", "100-300", ">300"]
    t = t.assign(forecast_size=pd.cut(t["pred"], metrics.BUCKET_EDGES, labels=labels, right=False))
    rows = []
    for (h, size), g in t.groupby(["horizon", "forecast_size"], observed=True):
        rows.append({"horizon": int(h), "forecast_size": str(size), "zone_hours": len(g),
                     "coverage": metrics.coverage(g["target"], g["lo"], g["hi"]),
                     "mean_width": float((g["hi"] - g["lo"]).mean())})
    return pd.DataFrame(rows)


def by_borough(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or settings.load()
    t = test_folds(preds, cfg)
    rows = []
    for (h, b), g in t.groupby(["horizon", "borough"], observed=True):
        rows.append({"horizon": int(h), "borough": b, "zones": g["zone_id"].nunique(),
                     "mae_model": metrics.mae(g["target"], g["pred"]), "mae_4w": metrics.mae(g["target"], g["base_4w"]),
                     "wape_model": metrics.wape(g["target"], g["pred"]), "wape_4w": metrics.wape(g["target"], g["base_4w"])})
    return pd.DataFrame(rows)


def by_hour(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or settings.load()
    t = test_folds(preds, cfg)
    t = t.assign(hod=t["target_hour"].dt.hour)
    rows = []
    for (h, hod), g in t.groupby(["horizon", "hod"], observed=True):
        rows.append({"horizon": int(h), "hour_of_day": int(hod), "wape_model": metrics.wape(g["target"], g["pred"]),
                     "wape_4w": metrics.wape(g["target"], g["base_4w"])})
    return pd.DataFrame(rows)


def compute(cfg: dict | None = None) -> dict:
    cfg = cfg or settings.load()
    p = load_predictions(cfg)
    return {"headline": headline(p, cfg), "improvement": improvement(p, cfg), "intervals": intervals(p, cfg),
            "interval_by_size": interval_by_size(p, cfg), "by_borough": by_borough(p, cfg), "by_hour": by_hour(p, cfg)}


def run(cfg: dict | None = None) -> dict:
    """Computes the pooled tables and writes them to artifacts/report_*.csv."""
    cfg = cfg or settings.load()
    out = compute(cfg)
    art = settings.artifacts_dir(cfg)
    for name, df in out.items():
        df.to_csv(art / f"report_{name}.csv", index=False)
    return out
