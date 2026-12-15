import numpy as np
import pandas as pd
import pytest

from zonepulse import metrics


def test_basic_metrics():
    y, p = np.array([10, 20, 30]), np.array([12, 18, 30])
    assert metrics.mae(y, p) == pytest.approx(4 / 3)
    assert metrics.wape(y, p) == pytest.approx(4 / 60)
    assert metrics.bias(y, p) == pytest.approx(0.0)
    assert metrics.bias(y, y + 6) == pytest.approx(18 / 60)


def _hot_frame():
    rows = []
    for hour in pd.date_range("2026-01-01", periods=5, freq="h"):
        for z in range(1, 41):
            rows.append((hour, z, 100 - z, 100 - z))  # prediction == target
    return pd.DataFrame(rows, columns=["target_hour", "zone_id", "target", "pred"])


def test_hotspot_precision_perfect_and_reversed():
    df = _hot_frame()
    assert metrics.hotspot_precision(df, "pred", k=10) == 1.0
    df["pred"] = -df["target"]  # exactly the wrong ranking
    assert metrics.hotspot_precision(df, "pred", k=10) == 0.0


def _heteroscedastic(n, seed, zones=40):
    """Zones differ in volume AND in how noisy they are, so one global scale cannot cover them all."""
    rng = np.random.default_rng(seed)
    zone = rng.integers(0, zones, n)
    vol = np.exp(rng.uniform(0, 6, zones))[zone] * np.exp(rng.normal(0, 0.3, n))
    noise = rng.uniform(5, 60, zones)[zone]           # per-zone gamma shape: small = very noisy
    y = rng.poisson(vol * rng.gamma(noise, 1 / noise))
    return zone, vol, y


def test_conformal_interval_covers_overall_by_size_and_by_zone():
    zone, lam, y = _heteroscedastic(300_000, 0)
    half = np.arange(len(y)) < 150_000
    fit = (np.arange(len(y)) % 2 == 1)[half]
    cal = metrics.conformal_fit(y[half], lam[half], zone[half], fit, 0.8)
    lo, hi = metrics.interval(lam[~half], zone[~half], cal)
    yt, lt, zt = y[~half], lam[~half], zone[~half]
    assert (lo >= 0).all() and (hi >= lo).all()
    assert metrics.coverage(yt, lo, hi) == pytest.approx(0.8, abs=0.02)
    for a, b in ((10, 30), (30, 100), (100, 300), (300, 1e9)):
        m = (lt >= a) & (lt < b)
        # only the marginal level is guaranteed; buckets must stay in a sensible band (a global Poisson scale gives < 0.6)
        assert 0.72 <= metrics.coverage(yt[m], lo[m], hi[m]) <= 0.93, (a, b)
    per_zone = pd.Series((yt >= lo) & (yt <= hi)).groupby(zt).mean()
    assert per_zone.min() > 0.65 and per_zone.max() < 0.93


def test_a_single_global_poisson_scale_would_undercover_busy_zones():
    """Documents why the interval is locally weighted."""
    zone, lam, y = _heteroscedastic(200_000, 1)
    r = np.abs(y - lam) / np.sqrt(lam + 1)
    q = np.quantile(r, 0.8)
    busy = lam >= 100
    assert (np.abs(y - lam) <= q * np.sqrt(lam + 1))[busy].mean() < 0.6


def test_block_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(1)
    day = pd.Series(np.repeat(np.arange(30), 24))
    err_good = np.abs(rng.normal(0, 1, len(day)))
    err_bad = err_good + 2
    diff, (lo, hi) = metrics.block_bootstrap_diff(day, err_good, err_bad, n=200)
    assert diff == pytest.approx(-2) and lo <= diff <= hi < 0
