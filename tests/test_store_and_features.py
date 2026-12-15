import numpy as np
import pandas as pd
import pytest

from zonepulse import features, store
from tests.conftest import make_demand


def test_grid_check_passes_and_detects_gap(demand):
    assert store.check_grid(store.connect_frame(demand))["gap_free"] is True
    holed = demand.drop(demand.index[500])
    assert store.check_grid(store.connect_frame(holed))["gap_free"] is False


def test_horizon_bounds():
    with pytest.raises(ValueError):
        features.feature_sql(0)
    with pytest.raises(ValueError):
        features.feature_sql(features.MAX_HORIZON + 1)


@pytest.mark.parametrize("h", [1, 6, 24])
def test_sql_features_match_independent_pandas_recompute(demand, h):
    con = store.connect_frame(demand)
    f = features.build(con, h)
    assert len(f) > 0 and not f[features.FEATURES].isna().any().any()

    sample = f.sample(200, random_state=1)
    for _, row in sample.iterrows():
        s = demand[demand["zone_id"] == row["zone_id"]].set_index("hour")["trips"]
        t = row["origin"]
        at = lambda k: float(s.loc[t - pd.Timedelta(hours=k)])
        assert row["y0"] == at(0) and row["y_l1"] == at(1) and row["y_l5"] == at(5)
        assert row["m24"] == pytest.approx(np.mean([at(k) for k in range(24)]), rel=1e-5)
        assert row["m168"] == pytest.approx(np.mean([at(k) for k in range(168)]), rel=1e-5)
        # seasonal features describe the TARGET hour in earlier weeks
        assert row["s1w"] == at(168 - h) and row["s4w"] == at(672 - h)
        assert row["base_4w"] == pytest.approx(np.mean([at(168 * k - h) for k in (1, 2, 3, 4)]), rel=1e-5)
        assert row["target"] == float(s.loc[t + pd.Timedelta(hours=h)])
        assert row["target_hour"] == t + pd.Timedelta(hours=h)


@pytest.mark.parametrize("h", [1, 24])
def test_features_ignore_everything_after_the_origin(demand, h):
    """Changing demand strictly after an origin must not change that origin's features."""
    con = store.connect_frame(demand)
    base = features.build(con, h)
    origin = base["origin"].sort_values().iloc[len(base) // 3]

    changed = demand.copy()
    changed.loc[changed["hour"] > origin, "trips"] += 1000
    other = features.build(store.connect_frame(changed), h)

    cols = ["zone_id"] + [c for c in features.FEATURES if c != "zone_id"] + ["base_1w", "base_4w"]
    a = base[base["origin"] == origin].sort_values("zone_id")[cols].reset_index(drop=True)
    b = other[other["origin"] == origin].sort_values("zone_id")[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_calendar_flags_follow_the_target_hour(demand):
    d = make_demand(n_hours=24 * 70, start="2025-11-01")
    f = features.build(store.connect_frame(d), 24)
    xmas = f[f["target_hour"].dt.date == pd.Timestamp("2025-12-25").date()]
    assert len(xmas) > 0 and (xmas["is_holiday"] == 1).all()
    eve = f[f["target_hour"].dt.date == pd.Timestamp("2025-12-24").date()]
    assert (eve["is_holiday_eve"] == 1).all()
    sat = f[f["target_hour"].dt.date == pd.Timestamp("2025-12-27").date()]
    assert (sat["day_of_week"] == 5).all() and (sat["is_weekend"] == 1).all()
