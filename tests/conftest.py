import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_demand(n_hours: int = 24 * 70, zones=(1, 2, 3), start="2026-01-05", seed=0) -> pd.DataFrame:
    """Synthetic gap-free hourly demand with a daily and weekly rhythm."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=n_hours, freq="h")
    frames = []
    for z in zones:
        base = 20 * z
        daily = 1 + 0.6 * np.sin((hours.hour - 8) / 24 * 2 * np.pi)
        weekly = np.where(hours.dayofweek >= 5, 0.7, 1.0)
        lam = base * daily * weekly
        frames.append(pd.DataFrame({
            "hour": hours, "zone_id": z, "borough": "Manhattan" if z % 2 else "Queens",
            "trips": rng.poisson(lam).astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def demand():
    return make_demand()
