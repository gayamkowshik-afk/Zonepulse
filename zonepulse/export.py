"""CSV extracts for Power BI / Excel: small, tidy tables that need no Python on the analyst's side."""
from __future__ import annotations

import pandas as pd

from . import settings, store


def run(cfg: dict | None = None) -> list[str]:
    cfg = cfg or settings.load()
    con = store.connect(cfg)
    art = settings.artifacts_dir(cfg)
    out = settings.path("exports", cfg)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(name: str, df: pd.DataFrame):
        df.to_csv(out / name, index=False)
        written.append(name)

    save("daily_by_borough.csv", con.execute(
        """
        SELECT CAST(hour AS DATE) AS date, borough, sum(trips) AS trips, sum(trips_yellow) AS yellow,
               sum(trips_green) AS green, sum(trips_fhv) AS fhv, sum(trips_fhvhv) AS fhvhv
        FROM demand GROUP BY ALL ORDER BY 1, 2
        """).df())
    save("zone_week_profile.csv", con.execute(
        """
        SELECT d.zone_id, z.zone, d.borough, isodow(hour) - 1 AS day_of_week, hour(hour) AS hour_of_day,
               round(avg(trips), 2) AS avg_trips
        FROM demand d JOIN zones z USING (zone_id) GROUP BY ALL ORDER BY 1, 4, 5
        """).df())
    save("dim_zone.csv", pd.read_csv(settings.path("zones", cfg)))
    for name in ("zone_personas.csv", "backtest_summary.csv", "unusual_days.csv", "daily_ratios.csv"):
        src = art / name
        if src.exists():
            save(name, pd.read_csv(src))
    return written
