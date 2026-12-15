"""Rebuilds the hourly demand mart from the public NYC TLC trip files.

For each month and service only the pickup time and pickup zone are read. Trips are counted per hour and zone, the
result is expanded to a complete zone x hour grid (hours without trips are 0) and written as one parquet partition
per month. A data-quality report counts every row that is dropped and why.

`base_url` may be a local folder with the same file names, which is how the tests run without a network.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import pandas as pd

from . import settings

ZONES = (1, 263)  # zones 264 (Unknown) and 265 (Outside of NYC) are counted in the report, not in the mart


def parse_months(spec: str) -> list[str]:
    if ":" in spec:
        a, b = spec.split(":")
        return [p.strftime("%Y-%m") for p in pd.period_range(a, b, freq="M")]
    return [pd.Period(spec, freq="M").strftime("%Y-%m")]


def file_url(base: str, service: str, month: str) -> str:
    return f"{base.rstrip('/')}/{service}_tripdata_{month}.parquet"


def service_month(con: duckdb.DuckDBPyConnection, url: str, pickup: str, zone: str, month: str) -> tuple[pd.DataFrame, dict]:
    """Hourly pickups of one service-month plus the counts of what was read and what was dropped."""
    start = pd.Period(month, freq="M").start_time
    end = start + pd.offsets.MonthBegin(1)
    con.execute("DROP TABLE IF EXISTS raw")
    con.execute(f'CREATE TEMP TABLE raw AS SELECT "{pickup}" AS pu, CAST("{zone}" AS INTEGER) AS zone FROM read_parquet(?)', [url])
    s, e = f"TIMESTAMP '{start}'", f"TIMESTAMP '{end}'"
    stats = con.execute(
        f"""
        SELECT count(*),
               count(*) FILTER (WHERE pu IS NULL),
               count(*) FILTER (WHERE pu IS NOT NULL AND (pu < {s} OR pu >= {e})),
               count(*) FILTER (WHERE pu >= {s} AND pu < {e} AND zone IS NULL),
               count(*) FILTER (WHERE pu >= {s} AND pu < {e} AND zone IN (264, 265)),
               count(*) FILTER (WHERE pu >= {s} AND pu < {e} AND zone BETWEEN {ZONES[0]} AND {ZONES[1]})
        FROM raw
        """
    ).fetchall()[0]
    keys = ["rows_read", "no_pickup_time", "pickup_outside_month", "no_pickup_zone", "zone_264_265", "rows_in_mart"]
    counts = dict(zip(keys, (int(x) for x in stats)))
    hourly = con.execute(
        f"""
        SELECT date_trunc('hour', pu) AS hour, zone AS zone_id, count(*) AS trips
        FROM raw WHERE pu >= {s} AND pu < {e} AND zone BETWEEN {ZONES[0]} AND {ZONES[1]}
        GROUP BY ALL
        """
    ).df()
    return hourly, counts


def build_month(con, month: str, cfg: dict, base_url: str, retries: int = 4, wait: int = 60):
    zones = pd.read_csv(settings.path("zones", cfg))
    zones = zones[zones["zone_id"].between(*ZONES)][["zone_id", "borough"]]
    start = pd.Period(month, freq="M").start_time
    hours = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")
    grid = pd.MultiIndex.from_product([hours, zones["zone_id"]], names=["hour", "zone_id"]).to_frame(index=False)
    grid = grid.merge(zones, on="zone_id")
    quality = {}
    for service, cols in cfg["ingest"]["services"].items():
        url = file_url(base_url, service, month)
        for attempt in range(retries):
            try:
                hourly, counts = service_month(con, url, cols["pickup"], cols["zone"], month)
                break
            except duckdb.HTTPException:
                if attempt == retries - 1:
                    raise
                time.sleep(wait)  # the TLC CDN throttles after a burst of requests
        quality[service] = counts
        grid = grid.merge(hourly.rename(columns={"trips": f"trips_{service}"}), on=["hour", "zone_id"], how="left")
    svc_cols = [f"trips_{s}" for s in cfg["ingest"]["services"]]
    grid[svc_cols] = grid[svc_cols].fillna(0).astype("int32")
    grid["trips_total"] = grid[svc_cols].sum(axis=1).astype("int32")
    cols = ["hour", "zone_id", "borough", "trips_total"] + svc_cols
    return grid.sort_values(["hour", "zone_id"])[cols].reset_index(drop=True), quality


def run(months: str, cfg: dict | None = None, out: str | None = None) -> dict:
    cfg = cfg or settings.load()
    base = cfg["ingest"]["base_url"]
    out_dir = Path(out) if out else settings.path("demand", cfg).parents[1]
    con = duckdb.connect()
    con.execute("PRAGMA threads=2")
    report = {}
    for month in parse_months(months):
        mart, quality = build_month(con, month, cfg, base)
        part = out_dir / f"month={month}"
        part.mkdir(parents=True, exist_ok=True)
        mart.to_parquet(part / "part.parquet", index=False)
        report[month] = quality
        print(f"{month}: {len(mart):,} zone-hours, {int(mart['trips_total'].sum()):,} trips", flush=True)
    art = settings.artifacts_dir(cfg)
    (art / "data_quality.json").write_text(json.dumps(report, indent=2))
    return report
