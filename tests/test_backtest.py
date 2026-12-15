import pandas as pd

from zonepulse import backtest, features, settings, store
from tests.conftest import make_demand

TINY = {"n_estimators": 20, "learning_rate": 0.2, "num_leaves": 7, "min_child_samples": 5, "subsample": 1.0,
        "subsample_freq": 0, "colsample_bytree": 1.0, "max_bin": 63, "objective": "poisson", "n_jobs": 1, "seed": 1}


def test_fold_never_trains_on_its_own_month_or_later():
    d = make_demand(n_hours=24 * 110, start="2026-01-01")
    f = features.build(store.connect_frame(d), 6)
    month = "2026-04"
    model, test, n_train = backtest.fit_predict_fold(f, month, TINY)
    start, end = backtest.month_bounds(month)
    assert test["target_hour"].min() >= start and test["target_hour"].max() < end
    assert n_train == (f["target_hour"] < start).sum()
    assert (test["pred"] >= 0).all() and test["pred"].notna().all()


def test_model_beats_seasonal_naive_on_a_regular_series():
    d = make_demand(n_hours=24 * 110, start="2026-01-01", seed=3)
    f = features.build(store.connect_frame(d), 1)
    _, test, _ = backtest.fit_predict_fold(f, "2026-04", {**TINY, "n_estimators": 80})
    err_model = (test["target"] - test["pred"]).abs().mean()
    err_naive = (test["target"] - test["base_1w"]).abs().mean()
    assert err_model < err_naive


def test_config_is_consistent():
    cfg = settings.load()
    assert all(1 <= h <= features.MAX_HORIZON for h in cfg["horizons"])
    ev = cfg["evaluation"]
    months = [ev["tuning_month"]] + ev["test_months"]
    assert months == sorted(months) and len(set(months)) == len(months)
    assert 0 < ev["interval_level"] < 1
