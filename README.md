# Dubai arrival congestion: predicting holding and approach delays at DXB from open ADS-B data

> **Disclaimer.** Experimental student project (M.Sc. learning project). Predictions are model estimates,
> not official information from Dubai Airports, the GCAA or any airline. Do not use them for operational
> or travel decisions. Aircraft are shown as anonymous dots; no identifiers are published.

**Live demo:** https://dxb-airspace.alqazzaaz.com · **Status:** v1, December 2026

![map screenshot](docs/img/map.png) <!-- TODO: add screenshot (no identifiers visible) -->

## What it does

When an arriving aircraft enters a 40 NM ring around Dubai International (DXB), the system predicts how
many minutes **longer than an unimpeded approach** it will need until touchdown. A second model warns
30–60 minutes ahead when the arrival flow is about to become congested. Both run as a service with a live
map, a replay mode on held-out days, daily model monitoring and automatic, gated retraining.

The target is a standard aviation KPI, not an invented one: EUROCONTROL's **Additional ASMA time**
(ICAO GANP **KPI08**, "additional time in terminal airspace"). It measures arrival queuing in the
terminal area: holding, vectoring and speed control.

## Results

Final numbers are filled in once, after the last training run (see *Evaluation* for why only once).

| Model | Held-out report days | Model MAE | Best simple rule | |
|---|---|---|---|---|
| Per-flight (at ring entry) | 21–31 Dec 2025 | _TBD_ | _TBD_ | |
| Early warning, window 30–60 min ahead | 21–31 Dec 2025 | _TBD_ | _TBD_ | |

Simple rules = predict the recent average (persistence) or the typical value for that hour of day.

**Where it fails, honestly:**
- **Coverage.** The data comes from volunteer receivers. Some months see almost every DXB arrival, others
  only ~25 % (December 2026 live). Counting features then undercount traffic. A coverage-degradation
  experiment (randomly hiding 25–75 % of aircraft on the test days) shows where the per-flight model stops
  beating the simple rules. Below that coverage the live page falls back to the time-of-day baseline and
  says so.
- **Lead time.** The per-flight prediction is made at ring entry, a median of ~17 min before landing.
  The early-warning model has no schedule data, so it cannot see a bank of arrivals that has not
  started yet. Its gain over the time-of-day rule is modest.
- **Not modelled:** weather, runway closures, special events. Reasons for congestion are not claimed.

## How it works

```mermaid
flowchart LR
  A[adsb.lol daily archive<br/>worldwide ADS-B traces] -->|stream + filter, daily timer| B[(Parquet per day<br/>airline traffic in a Dubai box)]
  L[adsb.lol live API] --> S
  B --> C[Labels: ring entry, touchdown,<br/>Additional ASMA time]
  C --> D[Features at ring entry<br/>+ trajectory geometry]
  D --> E[XGBoost per-flight<br/>+ 30-60 min forecast]
  E -->|gate on selection period| R[MLflow registry<br/>alias champion]
  R --> S[FastAPI + Leaflet map<br/>live / replay]
  B --> M[Daily monitor:<br/>coverage, error, drift] --> Y[Sentry alert]
```

**Labels.** Touchdown is the first point aligned with a runway centreline (runways from OpenStreetMap)
that is on the ground or just before the threshold. Ring entry is interpolated between the last point
outside and the first point inside 40 NM. Only continuously tracked flights get a label, because coverage
gaps would otherwise bias transit times low. The unimpeded reference is the 5th percentile of transit
times per *entry sector × landing runway*, following EUROCONTROL's method, computed **from training data
only**. Deviations from EUROCONTROL are documented: night flights are kept (DXB is busiest at night),
and references come from the training period instead of including the scored month.

**Features** use only what is known at ring entry: aircraft in the ring, entries in the last 15/30/60 min,
recent additional times of flights that already landed, runway direction, entry sector, time of day,
estimated coverage, and holding activity.

**Geometry (GIS).** Path length with geodesic distances (pyproj, WGS84). Holding loops are detected as
≥ 360° of accumulated turn within 15 min that closes within 8 km. Holding minutes are aggregated on an H3
hexagon grid (resolution 6). Holding turned out to be the clearest picture of *where* the extra time is
absorbed: on a congested day ~40 % of arrivals flew loops, compared with ~6 % on a normal day.

## Evaluation

Chronological, by day, with three disjoint periods:

| Period | Days | Used for |
|---|---|---|
| Train | usable days before 30 Nov 2025 | fitting, reference times |
| Selection | 30 Nov – 20 Dec 2025 | early stopping, feature and hyperparameter choices, promotion gate |
| Report | 21 – 31 Dec 2025 | final score only, never used for a decision |

The served model is refit on train + selection with the number of trees chosen on selection. Days count
as usable when the DXB landing count shows near-full coverage **and** at least 60 % of arrivals got a
valid label. A learning curve (models trained on 7 to 240 days) is scored on the selection period.

## MLOps

- **Data pipeline:** daily import timer (systemd) streams the adsb.lol release and keeps only allowlisted
  airline traffic. A per-day feature cache rebuilds only what changed.
- **Retraining trigger:** the set of usable days changed, or the label/feature code, evaluation rules or
  hyperparameters changed (fingerprint). Calendar retraining alone would refit the same data.
- **Champion/challenger:** each model is gated on its own, on the selection period. It must beat the best
  simple rule and be no worse than the champion. Every challenger is logged to MLflow and the model
  history. A promoted one gets the registry alias `champion`, and old champions are archived.
- **Monitoring:** every day on yesterday's data: coverage, error vs baselines, and feature drift (PSI)
  split into data-collection drift and normal condition shifts. Alerts go to Sentry only when coverage is
  high enough to trust the numbers.
- **CI:** ruff + pytest, plus Docker builds of the app and jobs images (GitHub Actions).
- **Leakage tests** check that features and forecast inputs never use information from after the
  prediction time.

## Data, licences, privacy

- ADS-B data: [adsb.lol](https://www.adsb.lol) (ODbL 1.0) and The OpenSky Network,
  https://opensky-network.org (backup collector, non-commercial research use).
- Runway geometry and map tiles: © OpenStreetMap contributors (ODbL).
- Only commercial airline traffic is stored. An allowlist built from Wikidata (CC0) plus a reviewed
  denylist drops military, government, VIP, private and training flights before anything is written.
- Raw data is **not** in this repository. The page shows anonymous, rounded positions only, with the live
  view delayed by 5 minutes.

## Run it

```bash
pip install -e ".[ml,geo,api,dev]"
airspace-import-adsblol --range 2025-11-01 2025-12-31   # ~4 min and ~15 MB per day
python -m airspace.pipeline refresh            # labels + trajectory cache
python -m airspace.train && python -m airspace.forecast
python -m airspace.replay 2025-12-30
uvicorn airspace.api:app                        # http://localhost:8000
pytest
```

Server deployment (Docker Compose on a small VPS, timers, backups): [docs/deploy.md](docs/deploy.md).
Exploratory analysis: [notebooks/eda.ipynb](notebooks/eda.ipynb).

## Repository

```
src/airspace/
  adsblol_archive.py  importer (archive -> Parquet)     collector.py / live.py  OpenSky / adsb.lol live
  events.py, labels.py  landing detection, ASMA labels    trajectory.py  path length, holding, H3
  features.py, forecast.py, train.py, tune.py, benchmark.py  models and evaluation
  pipeline.py, monitor.py  retraining, gate, registry, monitoring
  api.py, replay.py, web/  service and map
```
