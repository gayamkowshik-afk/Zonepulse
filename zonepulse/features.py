"""SQL feature builder for direct multi-horizon demand forecasting.

A row is one (zone, forecast origin t) pair. The target is the demand at t + h hours. Every feature uses
only hours <= t, which is guaranteed by construction:

* origin features read the past with LAG offsets >= 0 and trailing frames that end at the current row;
* "seasonal" features describe the *target* hour s = t + h one, two, three and four weeks earlier,
  i.e. LAG(trips, 168k - h), which is always in the past of t as long as h < 168.

The window functions rely on a gap-free hourly grid per zone (see store.check_grid).
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

MAX_HORIZON = 167  # the weekly seasonal lags must stay in the past of the origin

CALENDAR = ["hour_of_day", "day_of_week", "is_weekend", "is_holiday", "is_holiday_eve"]
ORIGIN = ["y0", "y_l1", "y_l2", "y_l5", "m3", "m24", "m168", "sd24", "level_vs_week"]
SEASONAL = ["s1w", "s2w", "s3w", "s4w", "s_mean", "s_std", "d1"]
CATEGORICAL = ["zone_id", "borough_code"]
FEATURES = CATEGORICAL + CALENDAR + ORIGIN + SEASONAL

BASELINES = {"seasonal_naive": "base_1w", "four_week_mean": "base_4w"}
BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island"]


def feature_sql(h: int) -> str:
    if not 1 <= h <= MAX_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}, got {h}")
    w = "PARTITION BY zone_id ORDER BY hour"
    return f"""
    WITH base AS (
        SELECT
            hour AS origin, zone_id, borough, trips AS y0,
            row_number() OVER ({w}) AS rn,
            lag(trips, 1) OVER ({w}) AS y_l1,
            lag(trips, 2) OVER ({w}) AS y_l2,
            lag(trips, 5) OVER ({w}) AS y_l5,
            avg(trips) OVER ({w} ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS m3,
            avg(trips) OVER ({w} ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) AS m24,
            avg(trips) OVER ({w} ROWS BETWEEN 167 PRECEDING AND CURRENT ROW) AS m168,
            stddev_samp(trips) OVER ({w} ROWS BETWEEN 23 PRECEDING AND CURRENT ROW) AS sd24,
            lag(trips, {168 - h}) OVER ({w}) AS s1w,
            lag(trips, {336 - h}) OVER ({w}) AS s2w,
            lag(trips, {504 - h}) OVER ({w}) AS s3w,
            lag(trips, {672 - h}) OVER ({w}) AS s4w,
            lag(trips, {24 - h}) OVER ({w}) AS d1,
            lead(trips, {h}) OVER ({w}) AS target
        FROM demand
    ),
    lvl AS (
        SELECT *,
               lag(m24, 168) OVER (PARTITION BY zone_id ORDER BY origin) AS m24_week_ago
        FROM base
    )
    SELECT
        origin,
        origin + INTERVAL {h} HOUR AS target_hour,
        zone_id, borough,
        hour(origin + INTERVAL {h} HOUR) AS hour_of_day,
        isodow(origin + INTERVAL {h} HOUR) - 1 AS day_of_week,
        CAST(isodow(origin + INTERVAL {h} HOUR) >= 6 AS TINYINT) AS is_weekend,
        c.is_holiday, c.is_holiday_eve,
        y0, y_l1, y_l2, y_l5, m3, m24, m168, sd24,
        (m24 + 1) / (m24_week_ago + 1) AS level_vs_week,
        s1w, s2w, s3w, s4w,
        (s1w + s2w + s3w + s4w) / 4.0 AS s_mean,
        list_aggr([s1w, s2w, s3w, s4w], 'stddev_samp') AS s_std,
        d1,
        s1w AS base_1w,
        (s1w + s2w + s3w + s4w) / 4.0 AS base_4w,
        target
    FROM lvl
    JOIN calendar c ON c."day" = CAST(origin + INTERVAL {h} HOUR AS DATE)
    WHERE rn > {672 + 1} AND target IS NOT NULL AND m24_week_ago IS NOT NULL
    """


def build(con: duckdb.DuckDBPyConnection, h: int) -> pd.DataFrame:
    """Feature table for horizon `h`, one row per (zone, origin hour) with a known target."""
    df = con.execute(feature_sql(h)).df()
    df["borough_code"] = pd.Categorical(df["borough"], categories=BOROUGHS).codes.astype("int8")
    df["zone_id"] = df["zone_id"].astype("int32")
    for col in ORIGIN + SEASONAL + ["target", "base_1w", "base_4w"]:
        df[col] = df[col].astype("float32")
    for col in CALENDAR:
        df[col] = df[col].astype("int8")
    return df.sort_values(["target_hour", "zone_id"]).reset_index(drop=True)


def as_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Selects the model columns and marks the categorical ones."""
    x = df[FEATURES].copy()
    for col in CATEGORICAL:
        x[col] = x[col].astype("category") if col == "zone_id" else x[col].astype("int8").astype("category")
    return x


def zone_universe(df: pd.DataFrame) -> np.ndarray:
    return np.sort(df["zone_id"].unique())
