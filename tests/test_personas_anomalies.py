import numpy as np
import pandas as pd

from zonepulse import anomalies, personas, store
from tests.conftest import make_demand


def _profile(shape_fn, zone_id, scale):
    rows = [(zone_id, d, h, scale * shape_fn(d, h)) for d in range(7) for h in range(24)]
    return pd.DataFrame(rows, columns=["zone_id", "dow", "hod", "avg_trips"])


def test_descriptors_and_clustering_separate_two_rhythms():
    commuter = lambda d, h: (3.0 if (d < 5 and 7 <= h <= 9) else 1.0)
    nightlife = lambda d, h: (3.0 if (d in (4, 5) and (h >= 22 or h <= 2)) else 1.0)
    flat = lambda d, h: 1.0
    frames = ([_profile(commuter, z, 20 + z) for z in range(1, 7)] + [_profile(nightlife, z, 20 + z) for z in range(7, 13)]
              + [_profile(flat, z, 20 + z) for z in range(13, 19)])
    desc, share = personas.descriptors(pd.concat(frames))
    assert desc.loc[1, "am_peak"] > desc.loc[7, "am_peak"]
    assert desc.loc[7, "late_weekend"] > desc.loc[1, "late_weekend"]
    k, km, _ = personas.cluster(share, desc["avg_trips_hour"] >= 1, (3, 3), seed=0)
    labels = pd.Series(km.labels_, index=share.index)
    assert all(labels.loc[a:b].nunique() == 1 for a, b in ((1, 6), (7, 12), (13, 18)))
    assert len({labels.loc[1], labels.loc[7], labels.loc[13]}) == 3
    names = personas.name_clusters(desc, labels)
    assert names[labels.loc[1]][0] == "Morning-rush origins"
    assert names[labels.loc[7]][0] == "Nightlife"


def test_anomalies_flag_a_collapsed_day_only():
    d = make_demand(n_hours=24 * 70, start="2026-01-05", seed=5)
    storm = pd.Timestamp("2026-02-10").date()
    d.loc[d["hour"].dt.date == storm, "trips"] = (d.loc[d["hour"].dt.date == storm, "trips"] * 0.3).astype(int)
    out = anomalies.daily_ratios(store.connect_frame(d), weeks=4)
    city = out[out["borough"] == "All NYC"].dropna(subset=["ratio"]).set_index("day")
    assert city.loc[pd.Timestamp(storm), "ratio"] < 0.5
    others = city.drop(pd.Timestamp(storm))
    assert others["ratio"].between(0.8, 1.2).mean() > 0.9
