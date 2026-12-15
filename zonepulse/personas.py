"""Zone personas: group the 263 taxi zones by the *shape* of their weekly demand.

Each zone becomes a 168-value vector (share of its weekly demand that falls in each hour of the week), so a quiet
residential zone and a busy one with the same rhythm land in the same group. K-means picks the groups; the number
of groups comes from the silhouette score. Zones with almost no demand are kept apart because their shape is noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import settings, store

MIN_TRIPS_PER_HOUR = 1.0  # below this a zone is "Low volume" and is not clustered

# (name, descriptor used to rank the groups, text shown in the app)
RULES = [
    ("Nightlife", "late_weekend", "Peaks late on Friday and Saturday nights."),
    ("Morning-rush origins", "am_peak", "A strong weekday 7-10am peak, typical of residential areas people leave in the morning."),
    ("Afternoon-peak zones", "pm_peak", "Weekday 4-8pm pickups carry an unusually large share of the week."),
    ("Weekend leisure", "weekend_share", "Busier on weekends than on weekdays."),
]


def weekly_profiles(con) -> pd.DataFrame:
    """Average trips for every zone x day-of-week x hour-of-day (long format)."""
    return con.execute(
        """
        SELECT zone_id, isodow(hour) - 1 AS dow, hour(hour) AS hod, avg(trips) AS avg_trips
        FROM demand GROUP BY ALL ORDER BY zone_id, dow, hod
        """
    ).df()


def descriptors(profile: pd.DataFrame) -> pd.DataFrame:
    """Interpretable shape descriptors per zone, computed from the 168-hour profile."""
    p = profile.pivot_table(index="zone_id", columns=["dow", "hod"], values="avg_trips")
    total = p.sum(axis=1)
    share = p.div(total, axis=0)
    wk = [c for c in p.columns if c[0] < 5]
    out = pd.DataFrame(index=p.index)
    out["avg_trips_hour"] = total / 168.0
    out["am_peak"] = p[[c for c in wk if 7 <= c[1] <= 9]].sum(axis=1) / p[wk].sum(axis=1)
    out["pm_peak"] = p[[c for c in wk if 16 <= c[1] <= 19]].sum(axis=1) / p[wk].sum(axis=1)
    late = [c for c in p.columns if (c[0] in (4, 5) and c[1] >= 22) or (c[0] in (5, 6) and c[1] <= 3)]
    out["late_weekend"] = share[late].sum(axis=1)
    out["weekend_share"] = p[[c for c in p.columns if c[0] >= 5]].sum(axis=1) / total
    out["night_share"] = share[[c for c in p.columns if c[1] <= 5]].sum(axis=1)
    out["flatness"] = 1.0 / (p.max(axis=1) / (total / 168.0))  # 1 = perfectly flat, small = spiky
    return out, share


def cluster(share: pd.DataFrame, mask: pd.Series, k_range, seed: int):
    X = share.loc[mask].to_numpy()
    best = None
    scores = {}
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        s = float(silhouette_score(X, km.labels_))
        scores[k] = s
        if best is None or s > best[0]:
            best = (s, k, km)
    _, k, km = best
    return k, km, scores


def name_clusters(desc: pd.DataFrame, labels: pd.Series, threshold: float = 0.25) -> dict[int, tuple[str, str]]:
    """Names each cluster after the rule it fits best.

    Scores are the cluster mean of a descriptor in units of the across-zone standard deviation. The best one-to-one
    assignment of clusters to rules (Hungarian algorithm) is used, so one cluster cannot take several names; a cluster
    whose best score is below `threshold` stays unnamed and becomes "All-day demand".
    """
    means = desc.groupby(labels).mean(numeric_only=True)
    spread = desc.std(ddof=0).replace(0, 1)
    z = (means - desc.mean()) / spread
    clusters = list(z.index)
    score = np.array([[z.loc[c, col] for _, col, _ in RULES] for c in clusters])
    dummy = np.full((len(clusters), len(clusters)), threshold)  # "no rule" option for every cluster
    rows, cols = linear_sum_assignment(-np.hstack([score, dummy]))
    names: dict[int, tuple[str, str]] = {}
    for r, c in zip(rows, cols):
        if c < len(RULES) and score[r, c] > threshold:
            names[clusters[r]] = (RULES[c][0], RULES[c][2])
    left = [c for c in clusters if c not in names]
    for n, cl in enumerate(left, start=1):
        label = "All-day demand" if len(left) == 1 else f"All-day demand {n}"
        names[cl] = (label, "No single peak stands out; demand is spread from the morning to late evening.")
    return names


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or settings.load()
    con = store.connect(cfg)
    profile = weekly_profiles(con)
    desc, share = descriptors(profile)
    mask = desc["avg_trips_hour"] >= MIN_TRIPS_PER_HOUR
    k, km, scores = cluster(share, mask, cfg["personas"]["k_range"], cfg["personas"]["seed"])
    labels = pd.Series(-1, index=desc.index)
    labels.loc[mask] = km.labels_
    names = name_clusters(desc[mask], labels[mask])
    names[-1] = ("Low volume", f"Fewer than {MIN_TRIPS_PER_HOUR:g} pickup per hour on average; the shape is mostly noise.")
    zones = pd.read_csv(settings.path("zones", cfg)).set_index("zone_id")
    out = desc.join(zones[["borough", "zone"]]).reset_index()
    out["cluster"] = labels.reindex(out["zone_id"]).to_numpy()
    out["persona"] = out["cluster"].map(lambda c: names[c][0])
    out["persona_note"] = out["cluster"].map(lambda c: names[c][1])
    top = out.sort_values("avg_trips_hour", ascending=False).groupby("persona")["zone"].apply(lambda s: ", ".join(s.head(3)))
    out["persona_note"] = out["persona_note"] + " Largest zones: " + out["persona"].map(top) + "."
    out = out.sort_values(["persona", "avg_trips_hour"], ascending=[True, False])
    art = settings.artifacts_dir(cfg)
    out.to_csv(art / "zone_personas.csv", index=False)

    prof = share.stack(["dow", "hod"]).rename("share").reset_index()
    prof["persona"] = prof["zone_id"].map(out.set_index("zone_id")["persona"])
    prof = prof.groupby(["persona", "dow", "hod"], as_index=False)["share"].mean()
    prof.to_csv(art / "persona_profiles.csv", index=False)
    pd.Series({"k": k, "silhouette_by_k": scores, "clustered_zones": int(mask.sum()),
               "low_volume_zones": int((~mask).sum())}).to_json(art / "persona_selection.json", indent=2)
    return out
