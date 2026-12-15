"""Unusual days: compare each day with the same weekday in the weeks around it."""
from __future__ import annotations

import pandas as pd

from . import settings, store


def daily_ratios(con, weeks: int = 4) -> pd.DataFrame:
    """Daily trips per borough and for the whole city, and the ratio to the median of the same weekday
    `weeks` weeks before and `weeks` weeks after (the day itself is excluded)."""
    offsets = [o for k in range(1, weeks + 1) for o in (-7 * k, 7 * k)]
    daily = con.execute(
        """
        SELECT CAST(hour AS DATE) AS day, borough, sum(trips) AS trips
        FROM demand GROUP BY ALL
        UNION ALL
        SELECT CAST(hour AS DATE), 'All NYC', sum(trips) FROM demand GROUP BY 1
        ORDER BY 1, 2
        """
    ).df()
    daily["day"] = pd.to_datetime(daily["day"])
    wide = daily.pivot(index="day", columns="borough", values="trips")
    expected = {}
    for b in wide.columns:
        cols = [wide[b].shift(freq=pd.Timedelta(days=o)) for o in offsets]  # value of day+o aligned to day
        neigh = pd.concat(cols, axis=1).reindex(wide.index)
        expected[b] = neigh.median(axis=1).where(neigh.notna().sum(axis=1) >= weeks)
    exp = pd.DataFrame(expected)
    exp.index.name, exp.columns.name = "day", "borough"
    wide.columns.name = "borough"
    out = (wide.reset_index().melt(id_vars="day", value_name="trips")
           .merge(exp.reset_index().melt(id_vars="day", value_name="expected"), on=["day", "borough"], how="left"))
    out["ratio"] = out["trips"] / out["expected"]
    out["weekday"] = out["day"].dt.day_name()
    return out


def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or settings.load()
    a = cfg["anomalies"]
    con = store.connect(cfg)
    d = daily_ratios(con, a["window_weeks"])
    cal = con.execute("SELECT * FROM calendar").df()
    cal["day"] = pd.to_datetime(cal["day"])
    d = d.merge(cal[["day", "is_holiday"]], on="day", how="left")
    d["flag"] = pd.cut(d["ratio"], [-float("inf"), a["low_ratio"], a["high_ratio"], float("inf")],
                       labels=["low", "normal", "high"], right=False).astype("object")
    d.loc[d["ratio"].isna(), "flag"] = "no reference"
    art = settings.artifacts_dir(cfg)
    d.to_csv(art / "daily_ratios.csv", index=False)
    unusual = d[(d["borough"] == "All NYC") & d["flag"].isin(["low", "high"])].sort_values("ratio")
    unusual.to_csv(art / "unusual_days.csv", index=False)
    return unusual
