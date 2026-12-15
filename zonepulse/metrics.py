"""Forecast metrics: accuracy, hotspot ranking quality and prediction-interval calibration."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9))


def bias(y, p) -> float:
    """Mean signed error as a share of mean demand (positive = over-forecast)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p - y).sum() / max(y.sum(), 1e-9))


def hotspot_precision(df: pd.DataFrame, pred_col: str, k: int = 20, target_col: str = "target") -> float:
    """Average share of the k busiest zones of an hour (by actual demand) that the forecast also puts in its top k.

    Ranks are broken by zone id, so hours with many tied zero counts do not inflate the score.
    """
    d = df[["target_hour", "zone_id", pred_col, target_col]].sort_values(["target_hour", "zone_id"])
    g = d.groupby("target_hour", sort=False)
    top_pred = g[pred_col].rank(method="first", ascending=False) <= k
    top_true = g[target_col].rank(method="first", ascending=False) <= k
    hits = (top_pred & top_true).groupby(d["target_hour"], sort=False).sum()
    return float((hits / k).mean())


def block_bootstrap_diff(day: pd.Series, err_a: np.ndarray, err_b: np.ndarray, n: int = 1000, seed: int = 7):
    """95% interval of mean(err_a) - mean(err_b) when whole days are resampled (hours of a day are correlated)."""
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(day)
    sums_a = np.bincount(codes, weights=err_a, minlength=len(uniques))
    sums_b = np.bincount(codes, weights=err_b, minlength=len(uniques))
    cnt = np.bincount(codes, minlength=len(uniques)).astype(float)
    diffs = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(uniques), len(uniques))
        diffs[i] = (sums_a[pick].sum() - sums_b[pick].sum()) / cnt[pick].sum()
    return float(np.mean(err_a) - np.mean(err_b)), (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


# ---- prediction intervals: locally weighted split conformal ------------------------------------------------
# Forecast error depends on how busy a zone-hour is and on the zone itself (an airport is harder than a
# residential zone with the same volume). The interval half-width is therefore  q * kappa_zone * g(forecast), where
#   g(forecast) = mean absolute error inside buckets of the forecast value,
#   kappa_zone  = how much worse (or better) than g the zone is,
# both fitted on one half of the calibration month (odd days) and the conformal quantile q on the other half.

BUCKET_EDGES = np.array([0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, np.inf])
MIN_BUCKET = 200          # buckets with fewer fitting rows use a pooled sqrt-scale instead
KAPPA_RANGE = (0.25, 4.0)


def _bucket(pred) -> np.ndarray:
    return np.clip(np.searchsorted(BUCKET_EDGES, np.asarray(pred, float), side="right") - 1, 0, len(BUCKET_EDGES) - 2)


def _quantile(r: np.ndarray, level: float) -> float:
    n = len(r)
    return float(np.quantile(r, min(1.0, math.ceil((n + 1) * level) / n)))


def _g(pred, g_table, pooled) -> np.ndarray:
    pred = np.asarray(pred, float)
    g = g_table[_bucket(pred)]
    return np.where(np.isnan(g), pooled * np.sqrt(pred + 1.0), g)


def conformal_fit(y, pred, zone, fit_mask, level: float = 0.8) -> dict:
    """Fits the scale on rows where `fit_mask` is True and the conformal quantile on the remaining rows."""
    y, pred, zone, fit_mask = (np.asarray(a) for a in (y, pred, zone, fit_mask))
    y, pred = y.astype(float), pred.astype(float)
    err = np.abs(y - pred)
    b = _bucket(pred)
    pooled = float(np.mean(err[fit_mask] / np.sqrt(pred[fit_mask] + 1.0)))
    g_table = np.full(len(BUCKET_EDGES) - 1, np.nan)
    for k in range(len(g_table)):
        m = fit_mask & (b == k)
        if m.sum() >= MIN_BUCKET:
            g_table[k] = max(err[m].mean(), 1e-3)
    ratio = err / _g(pred, g_table, pooled)
    kappa = pd.Series(ratio[fit_mask]).groupby(zone[fit_mask]).mean().clip(*KAPPA_RANGE)
    k_all = pd.Series(zone).map(kappa).fillna(1.0).to_numpy()
    cal = ~fit_mask
    q = _quantile(err[cal] / (k_all[cal] * _g(pred[cal], g_table, pooled)), level)
    return {"g_table": g_table, "pooled": pooled, "kappa": kappa, "q": q}


def interval(pred, zone, cal: dict):
    """Interval around `pred` for the given zones; the lower bound is clipped at zero."""
    pred = np.asarray(pred, float)
    k = pd.Series(np.asarray(zone)).map(cal["kappa"]).fillna(1.0).to_numpy()
    half = cal["q"] * k * _g(pred, cal["g_table"], cal["pooled"])
    return np.maximum(pred - half, 0.0), pred + half


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= lo) & (y <= hi)))
