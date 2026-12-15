# ZonePulse: hourly ride-demand forecasting for NYC taxi zones

**Where will ride demand be in the next 1, 6 and 24 hours, and how sure are we?**
ZonePulse analyses 350.8 million NYC taxi and ride-hail pickups (June 2025 to July 2026, 263 zones) and forecasts
hourly demand per zone with a prediction interval for each forecast.

Built by Gayam Sai Kowshik Reddy, NIT Raipur (Electronics & Communication Engineering), as a data analyst portfolio project.

**Live demo: https://zonepulse-xtiq.onrender.com**

![City pulse](docs/images/city_pulse.png)

## What is in it

| Part | What it does | Where |
| --- | --- | --- |
| SQL feature store | Every lag, rolling and "same hour in earlier weeks" feature is a DuckDB window function over the parquet files | `zonepulse/features.py` |
| Direct multi-horizon model | One LightGBM (Poisson objective) per horizon: 1 h, 6 h and 24 h ahead | `zonepulse/model.py` |
| Rolling-origin backtest | Expanding window, one fold per month, hyper-parameters picked on a separate tuning month | `zonepulse/backtest.py` |
| Two baselines | Same hour one week earlier, and the mean of the same hour over the last four weeks | `zonepulse/features.py` |
| Prediction intervals | Locally weighted split conformal intervals (80% target), calibrated on the previous month | `zonepulse/metrics.py` |
| Hotspot metric | Share of the 20 busiest zones of each hour that the forecast also ranks in its top 20 | `zonepulse/metrics.py` |
| Zone personas | K-means on each zone's 168-hour demand shape | `zonepulse/personas.py` |
| Unusual days | Each day against the same weekday four weeks before and after | `zonepulse/anomalies.py` |
| Ingest | Rebuilds the hourly mart from the public TLC files, with a per-service data-quality report | `zonepulse/ingest.py` |
| Dashboard | Streamlit, four tabs: City pulse, Zone personas, Forecast desk, Model report | `app/streamlit_app.py` |
| Power BI / Excel extracts | Tidy CSVs written by `python -m zonepulse export` | `exports/`, `docs/powerbi.md` |
| Tests | 22 tests, no network needed | `tests/` |

## Results

Rolling-origin backtest: for every month the model is trained on **all earlier months** and then forecasts that month.
March 2026 is the tuning fold (objective and tree size were chosen there, on horizon 1 only) and is not scored.
The numbers below pool April, May, June and July 2026: **770,064 zone-hours** per horizon.
Produced by `python -m zonepulse backtest` and `python -m zonepulse report`.

| Horizon | Model | MAE | WAPE | Hotspot hit-rate (top 20) |
| --- | --- | --- | --- | --- |
| 1 h | **LightGBM** | **13.27** | **10.1%** | **88.9%** |
| 1 h | 4-week mean | 17.64 | 13.4% | 86.3% |
| 1 h | Same hour last week | 21.49 | 16.3% | 83.3% |
| 6 h | **LightGBM** | **15.82** | **12.0%** | **87.3%** |
| 24 h | **LightGBM** | **16.08** | **12.2%** | **87.1%** |

The baselines do not depend on the horizon (they only use the same hour in earlier weeks), so they are listed once.
MAE is trips per zone and hour; WAPE is total absolute error divided by total actual trips.

| Horizon | MAE change vs 4-week mean [95% interval] | MAE change vs last week [95% interval] |
| --- | --- | --- |
| 1 h | −4.36 [−5.02, −3.74] (**−24.7%**) | −8.22 [−9.10, −7.33] (−38.2%) |
| 6 h | −1.82 [−2.28, −1.42] (−10.3%) | −5.67 [−6.39, −4.96] (−26.4%) |
| 24 h | −1.56 [−2.01, −1.19] (−8.8%) | −5.41 [−6.16, −4.70] (−25.2%) |

The intervals come from a paired bootstrap over whole days (1000 resamples, seed 7), because the hours of one day are correlated.

What this says in plain words:

- **One hour ahead the model is clearly better than a strong baseline** (25% lower MAE than the 4-week mean).
- **Further ahead the gain shrinks to 9-10%.** Demand six or more hours out is mostly the weekly pattern, which the
  4-week mean already captures. On the tuning month the 24-hour model was no better than the baseline (WAPE 13.6% vs 13.5%),
  so the 24-hour gain is real over April to July but not guaranteed in every month.
- **Feature importance explains why.** By gain, the 4-week seasonal mean carries 76% (1 h) to 87% (24 h) of the model; the
  current level `y0` adds 18% at 1 h and almost nothing at 24 h (`artifacts/feature_importance.csv`).
- Manhattan gains most at 1 h (WAPE 9.3% vs 13.3%); EWR (one zone, about 1 trip per hour) stays hard (WAPE 72%).

![Forecast desk](docs/images/forecast_desk.png)

### Prediction intervals

Target coverage is 80%. Each month is calibrated on the previous month's out-of-sample errors.

| Horizon | Apr | May | Jun | Jul | Mean width (trips) |
| --- | --- | --- | --- | --- | --- |
| 1 h | 82.7% | 79.0% | 79.4% | 80.9% | 42.7 |
| 6 h | 84.7% | 78.0% | 79.0% | 80.2% | 51.3 |
| 24 h | 86.2% | 77.6% | 79.3% | 80.5% | 53.3 |

Coverage by forecast size is between 78% and 89% in every bucket and zone-level coverage stays within 78% to 85% for about 90% of
zones (`artifacts/report_interval_by_size.csv`). Quiet zone-hours (under 3 trips) are slightly over-covered because counts are
discrete; zone-hours above 300 trips are over-covered by about 6 points.

A first version used one global Poisson-style scale and looked fine on average (80% overall), but covered only about 28% of
one week of LaGuardia Airport. That is why the final interval scales with the forecast size *and* with each zone's own error level
(`tests/test_metrics.py` keeps a test that documents the failure).

### Zone personas

![Zone personas](docs/images/zone_personas.png)

Silhouette score picks 4 groups out of 3 to 8 (0.34; k = 5 to 8 drop to 0.17-0.19), so the separation is moderate and the
names are descriptions of shape, not hard categories. 7 zones with under 1 pickup per hour are kept apart.

| Persona | Zones | Share of demand | Shape |
| --- | --- | --- | --- |
| Morning-rush origins | 159 | 45.3% | strong weekday 7-10 am peak (residential) |
| All-day demand | 73 | 45.1% | no single peak; airports, Midtown, central Manhattan |
| Nightlife | 13 | 9.1% | Friday and Saturday late nights (East and West Village, Lower East Side) |
| Afternoon-peak zones | 11 | 0.5% | weekday 4-8 pm (large parks) |
| Low volume | 7 | 0.0% | too few trips to cluster |

### Unusual days

Days more than 20% away from the same weekday in the four weeks before and after (`artifacts/unusual_days.csv`):
**2026-02-23 (24% of normal)** and **2026-01-25 (45%)** are by far the largest drops; the rest are holiday-season days
(Thanksgiving weekend, Christmas, New Year, 4 July) plus 2025-12-12 and 2026-02-08 (+21%). No cause is claimed for the two big drops.

## How it works

```mermaid
flowchart LR
    tlc["NYC TLC trip files"] -->|ingest.py| mart["Hourly zone mart (parquet)"]
    mart --> store["DuckDB views"]
    store --> feats["SQL features per horizon"]
    feats --> bt["Rolling-origin backtest (LightGBM)"]
    bt --> pred["Stored forecasts + intervals"]
    store --> pers["Personas"] & anom["Unusual days"]
    pred --> report["Pooled report"] --> app["Streamlit app"]
    pers --> app
    anom --> app
    store --> app
    report --> exports["CSV extracts for Power BI"]
```

**No look-ahead by construction.** For a forecast made at hour *t* for hour *t + h*:

- origin features use only hours up to *t* (`LAG` with non-negative offsets, trailing window frames);
- "seasonal" features describe the target hour in earlier weeks, `LAG(trips, 168k − h)`, always in the past of *t*;
- a fold trains only on rows whose **target hour** is before the fold month.

`tests/test_store_and_features.py` checks the SQL features against an independent pandas recomputation and changes all
data after an origin to prove that the features of that origin do not move.

**Design choices**

- *Direct* models per horizon instead of one recursive model: no error accumulation, and each horizon is evaluated honestly.
- *Poisson objective*: demand is a count. Chosen on the tuning month against L1, log-L2 and a larger tree (`artifacts/tuning.json`).
- *4-week mean as the main baseline*: a seasonal naive baseline alone flatters the model (38% at 1 h versus 25% against the 4-week mean).
- *Weighted conformal intervals* instead of a model per quantile: one extra calibration step per fold, no retraining.

## Run it

```bash
pip install -r requirements-dev.txt          # Python 3.13
python -m zonepulse check                     # validate the demand grid
python -m zonepulse tune                      # optional, ~3 min: objective / tree size on the tuning month
python -m zonepulse backtest                  # ~17 min on 2 CPU cores: 15 model fits, saves forecasts + intervals
python -m zonepulse recalibrate               # optional: new interval level without retraining
python -m zonepulse personas && python -m zonepulse anomalies
python -m zonepulse report && python -m zonepulse export
streamlit run app/streamlit_app.py
pytest -q                                     # 22 tests, no network
```

All of the outputs are already committed in `artifacts/` and `exports/`, so the app and the tests run straight away.
Settings (horizons, folds, interval level, model parameters) are in `configs/zonepulse.yaml`.

To rebuild the mart from the source (needs network access to the TLC CDN):
`python -m zonepulse ingest --months 2025-06:2026-07`. It reads two columns of each parquet file, retries when the CDN
throttles, writes one partition per month and reports every dropped row per service in `artifacts/data_quality.json`.

## Deploy on Render (one service for front end and back end)

Streamlit serves the page and runs the Python code in the same process, so one Render web service is the whole deployment.

1. Push this folder to a GitHub repository (include `artifacts/backtest_predictions.parquet`, 24 MB, and `data/`).
2. In Render: **New → Blueprint**, pick the repository. `render.yaml` sets everything up:
   build `pip install -r requirements-app.txt`, start `streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0`,
   health check `/_stcore/health`.
3. Wait for the first build; the app is then live at `https://zonepulse.onrender.com` (or the name Render assigns).

The app reads the forecasts with DuckDB queries and the report tables from CSV, so it uses about 270 MB of memory and fits the free 512 MB plan.
A free service sleeps after 15 minutes without traffic and takes about a minute to wake up. Training and the backtest are not run on Render;
re-run them locally and push the updated `artifacts/`.

## Data

NYC TLC trip records for yellow, green, FHV and high-volume FHV (Uber, Lyft and similar). The hourly zone aggregates in
`data/demand_hourly/` are the pre-aggregated files from an MIT-licensed public repository (see `THIRD_PARTY_NOTICES.md`),
which keeps this project runnable offline; all code here is original. `ingest.py` is tested against synthetic TLC-format files
(row counts, drops and the zero-filled grid), but it has **not** been run against the live TLC servers.

## Limitations

- **It is a backtest, not a live service.** The app replays stored forecasts.
- **FHV is mostly unusable.** Most FHV rows carry no pickup zone, so the "all services" total under-counts that service.
- **No weather, events or flight data.** The model only sees past demand and the calendar, which is why airport zones are the hardest big zones.
- **The tuning was small.** Four configurations on one month and one horizon; the 6 h and 24 h models reuse those settings.
- **Daylight saving time.** Timestamps are New York wall-clock time; the repeated November hour and the missing March hour are left as they are.
- **Persona groups are moderately separated** (silhouette 0.34), and "Afternoon-peak zones" is mostly parks.
- **Intervals are marginal, not guaranteed per zone-hour.** Coverage by size and by zone is reported rather than assumed.
- **June and July 2026 overlap the FIFA World Cup**; nothing here attributes any change in accuracy to it.

## Project layout

```
configs/zonepulse.yaml      all settings
zonepulse/                  store, features, model, backtest, metrics, report, personas, anomalies, ingest, export, cli
app/streamlit_app.py        dashboard
tests/                      22 tests
artifacts/                  backtest forecasts, summaries, personas, unusual days, tuning, feature importance
exports/                    CSV extracts for Power BI / Excel
data/                       hourly demand mart (14 monthly partitions) and zone reference files
docs/                       Power BI guide and screenshots
```

MIT licence, see `LICENSE`. Third-party notices: `THIRD_PARTY_NOTICES.md`.
