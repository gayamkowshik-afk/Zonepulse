"""DuckDB access layer.

Everything analytical in ZonePulse is SQL over the hourly demand parquet files: this module opens an
in-memory DuckDB connection and registers the views the other modules query.
"""
from __future__ import annotations

import duckdb
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import settings


def holiday_table(start: str, end: str) -> pd.DataFrame:
    """One row per calendar day with a US federal holiday flag and a 'day before a holiday' flag."""
    days = pd.date_range(start, end, freq="D")
    holidays = USFederalHolidayCalendar().holidays(start=days.min(), end=days.max() + pd.Timedelta(days=1))
    out = pd.DataFrame({"day": days.date})
    out["is_holiday"] = days.isin(holidays).astype("int8")
    out["is_holiday_eve"] = (days + pd.Timedelta(days=1)).isin(holidays).astype("int8")
    return out


def connect(cfg: dict | None = None, threads: int = 2, memory_limit: str = "4GB") -> duckdb.DuckDBPyConnection:
    """Opens a connection with views `demand`, `zones` and `calendar` registered."""
    cfg = cfg or settings.load()
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads}")
    con.execute(f"PRAGMA memory_limit='{memory_limit}'")
    demand_glob = str(settings.path("demand", cfg))
    con.execute(
        f"""
        CREATE VIEW demand AS
        SELECT hour, zone_id, borough, trips_total AS trips,
               trips_yellow, trips_green, trips_fhv, trips_fhvhv
        FROM read_parquet('{demand_glob}')
        """
    )
    zones = pd.read_csv(settings.path("zones", cfg))
    con.register("zones", zones)
    lo, hi = con.execute("SELECT min(hour)::DATE, max(hour)::DATE + 40 FROM demand").fetchall()[0]
    cal = holiday_table(str(lo), str(hi))
    con.register("calendar", cal)
    return con


def check_grid(con: duckdb.DuckDBPyConnection) -> dict:
    """The forecasting features use row offsets, so each zone must have a gap-free hourly grid."""
    row = con.execute(
        """
        WITH per_zone AS (
            SELECT zone_id, count(*) AS n, min(hour) AS first_h, max(hour) AS last_h
            FROM demand GROUP BY zone_id
        )
        SELECT count(*) AS zones,
               min(n) AS min_rows, max(n) AS max_rows,
               bool_and(n = date_diff('hour', first_h, last_h) + 1) AS gap_free,
               count(DISTINCT first_h) = 1 AND count(DISTINCT last_h) = 1 AS same_span
        FROM per_zone
        """
    ).fetchall()[0]
    keys = ["zones", "min_rows", "max_rows", "gap_free", "same_span"]
    return dict(zip(keys, row))


def connect_frame(demand: pd.DataFrame, zones: pd.DataFrame | None = None, threads: int = 1) -> duckdb.DuckDBPyConnection:
    """Same views as `connect`, but over an in-memory frame (used by the tests and for what-if experiments).

    `demand` needs the columns hour, zone_id, borough and trips; missing service columns are filled with 0.
    """
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads}")
    d = demand.copy()
    for col in ("trips_yellow", "trips_green", "trips_fhv", "trips_fhvhv"):
        if col not in d:
            d[col] = 0
    con.register("demand_src", d)
    con.execute("CREATE VIEW demand AS SELECT hour, zone_id, borough, trips, trips_yellow, trips_green, trips_fhv, trips_fhvhv FROM demand_src")
    if zones is None:
        zones = d[["zone_id", "borough"]].drop_duplicates().assign(zone="z" + d["zone_id"].astype(str), service_zone="")
    con.register("zones", zones)
    lo, hi = d["hour"].min().date(), d["hour"].max().date() + pd.Timedelta(days=40)
    con.register("calendar", holiday_table(str(lo), str(hi)))
    return con
