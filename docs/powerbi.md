# Using ZonePulse in Power BI or Excel

`python -m zonepulse export` writes tidy CSV files to `exports/`, so no Python is needed on the analyst's side.

| File | Grain | Use it for |
| --- | --- | --- |
| `daily_by_borough.csv` | date x borough | trend lines, service mix (yellow, green, FHV, FHVHV) |
| `zone_week_profile.csv` | zone x day of week x hour | weekly heatmaps, zone comparison |
| `dim_zone.csv` | zone | slicers; join on `zone_id` |
| `zone_personas.csv` | zone | colour a map or table by persona |
| `daily_ratios.csv` | date x borough | calendar heatmap of "% of the usual weekday" |
| `unusual_days.csv` | day | table of days far from normal |
| `backtest_summary.csv` | horizon x month | accuracy cards and model-vs-baseline charts |

## Suggested model

1. **Get data → Folder** (or Text/CSV for each file) and load the files above.
2. Relationships: `zone_week_profile[zone_id]` → `dim_zone[zone_id]` and `zone_personas[zone_id]` → `dim_zone[zone_id]` (many to one, single direction).
3. Measures:
   - `Trips = SUM(daily_by_borough[trips])`
   - `Usual weekday trips = AVERAGEX(daily_ratios, daily_ratios[expected])`
   - `WAPE Model = AVERAGE(backtest_summary[wape_model])`
   - `WAPE Baseline = AVERAGE(backtest_summary[wape_four_week_mean])`
4. Pages: **City** (daily trips by borough, weekday-by-hour matrix from `zone_week_profile`), **Zones** (filled map or table coloured by `persona`), **Model** (WAPE by horizon, model vs 4-week mean).

Pickup zone names are in `dim_zone[zone]`. A filled map needs the zone shapes: use `data/ref/taxi_zones.geojson` with the Shape map visual (it is in standard GeoJSON, key `location_id`).
