import duckdb
import pandas as pd
import pytest

from zonepulse import ingest, settings


def _write(tmp_path, service, pickup_col, zone_col, rows):
    df = pd.DataFrame(rows, columns=[pickup_col, zone_col])
    df[pickup_col] = pd.to_datetime(df[pickup_col])
    duckdb.connect().execute(f"COPY (SELECT * FROM df) TO '{tmp_path}/{service}_tripdata_2026-01.parquet' (FORMAT parquet)")


@pytest.fixture()
def tlc_folder(tmp_path):
    cfg = settings.load()
    svc = cfg["ingest"]["services"]
    _write(tmp_path, "yellow", svc["yellow"]["pickup"], svc["yellow"]["zone"], [
        ("2026-01-01 00:10", 4), ("2026-01-01 00:50", 4), ("2026-01-01 01:05", 4),
        ("2026-01-01 01:30", 264), ("2025-12-31 23:59", 4),   # unknown zone, outside the month
        ("2026-01-31 23:30", 79), (None, 4), ("2026-01-02 10:00", None),
    ])
    _write(tmp_path, "green", svc["green"]["pickup"], svc["green"]["zone"], [("2026-01-01 00:20", 7)])
    _write(tmp_path, "fhv", svc["fhv"]["pickup"], svc["fhv"]["zone"], [("2026-01-01 00:40", None), ("2026-01-01 00:45", 4)])
    _write(tmp_path, "fhvhv", svc["fhvhv"]["pickup"], svc["fhvhv"]["zone"], [("2026-01-01 00:00", 4)] * 3 + [("2026-01-01 02:00", 265)])
    return tmp_path


def test_parse_months():
    assert ingest.parse_months("2026-01") == ["2026-01"]
    assert ingest.parse_months("2025-11:2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]


def test_build_month_counts_every_row_once(tlc_folder):
    cfg = settings.load()
    con = duckdb.connect()
    mart, quality = ingest.build_month(con, "2026-01", cfg, str(tlc_folder))

    assert len(mart) == 31 * 24 * 263                           # complete zone x hour grid
    cell = lambda h, z: mart[(mart["hour"] == h) & (mart["zone_id"] == z)].iloc[0]
    assert cell("2026-01-01 00:00", 4)["trips_yellow"] == 2
    assert cell("2026-01-01 00:00", 4)["trips_fhvhv"] == 3
    assert cell("2026-01-01 00:00", 4)["trips_fhv"] == 1
    assert cell("2026-01-01 00:00", 4)["trips_total"] == 6
    assert cell("2026-01-01 00:00", 7)["trips_green"] == 1
    assert cell("2026-01-31 23:00", 79)["trips_yellow"] == 1
    assert cell("2026-01-01 05:00", 100)["trips_total"] == 0   # empty hours are explicit zeros

    y = quality["yellow"]
    assert y == {"rows_read": 8, "no_pickup_time": 1, "pickup_outside_month": 1, "no_pickup_zone": 1,
                 "zone_264_265": 1, "rows_in_mart": 4}
    assert quality["fhv"]["no_pickup_zone"] == 1 and quality["fhvhv"]["zone_264_265"] == 1
    kept = sum(q["rows_in_mart"] for q in quality.values())
    assert kept == mart["trips_total"].sum()


def test_run_writes_partition_and_report(tlc_folder, tmp_path):
    cfg = settings.load()
    cfg = {**cfg, "ingest": {**cfg["ingest"], "base_url": str(tlc_folder)}, "paths": {**cfg["paths"], "artifacts": str(tmp_path / "art")}}
    out = tmp_path / "mart"
    report = ingest.run("2026-01", cfg, str(out))
    assert (out / "month=2026-01" / "part.parquet").exists()
    assert (tmp_path / "art" / "data_quality.json").exists() and "2026-01" in report
