# Dubai arrival congestion: predicting holding and approach delays at DXB from open ADS-B data

> **Disclaimer.** Experimental student project (M.Sc. learning project). Predictions are model estimates,
> not official information from Dubai Airports, the GCAA or any airline. Do not use them for operational
> or travel decisions. Aircraft are shown as anonymous dots; no identifiers are published.

**Live demo:** https://dxb-airspace.alqazzaaz.com · **Status:** v1, December 2026

![Replay of 30 Dec 2025 at 04:30 Dubai time](docs/img/map.png)

## What it does

When an arriving aircraft enters a 40 NM ring around Dubai International (DXB), the system predicts how
many minutes **longer than an unimpeded approach** it will need until touchdown. A second model warns
30 minutes ahead when the arrival flow is about to become congested. Both run as a service with a map
that replays held-out days with the model's predictions, plus daily model monitoring and automatic, gated
retraining. The live view shows current traffic (delayed 5 min) with a per-flight prediction for each
aircraft inside the ring, made by a separate live model (see *Live predictions*), but only when yesterday's
data passed the data-quality check.

The target is a standard aviation KPI, not an invented one: EUROCONTROL's **Additional ASMA time**
(ICAO GANP **KPI08**, "additional time in terminal airspace"). It measures arrival queuing in the
terminal area: holding, vectoring and speed control.

## Results

Scored once on the held-out report days (21–31 Dec 2025), after all decisions were made on the selection
period (see *Evaluation*). MAE in minutes of additional time per arrival.

| Model | Model MAE | Best simple rule | Improvement |
|---|---|---|---|
| Per-flight, predicted at ring entry (6,614 arrivals) | **2.72** | 5.02 (persistence) | 46 % |
| Forecast: mean of arrivals entering 30–60 min ahead | **3.13** | 3.75 (hour of day) | 17 % |
| Forecast: 60–90 min ahead (not shown on the page) | 3.47 | 3.75 (hour of day) | 7 % |

| Early warning "Heavy or worse" (30–60 min ahead) | Precision | Recall |
|---|---|---|
| Model | 0.79 | 0.58 |
| Typical value for the hour | 0.76 | 0.55 |

Simple rules = predict the recent average of landed flights (persistence) or the typical value for that hour
of day. For scale: always predicting zero extra time gives an MAE of 9.3 min on the report days.

**Walk-forward backtest.** To check that the result is not specific to late December, the per-flight model
was retrained month by month on all earlier usable days (expanding window) and tested on the next month.
95 % confidence intervals come from a bootstrap over days.

| Test month | Training days | Model MAE | Best simple rule | Gain [95 % CI] |
|---|---|---|---|---|
| Aug 2025 | 31 | 2.46 | 3.56 | 1.09 [0.88, 1.38] |
| Sep 2025 | 53 | 2.17 | 4.01 | 1.83 [1.65, 2.07] |
| Oct 2025 | 75 | 2.06 | 3.63 | 1.56 [1.48, 1.65] |
| Nov 2025 | 105 | 2.30 | 4.11 | 1.81 [1.61, 2.06] |
| **Pooled** | | **2.24** | 3.84 | **1.60 [1.49, 1.72]** |

The 30-min forecast gains less but consistently: pooled 2.22 vs 2.50 min, gain 0.28 [0.23, 0.33].

**2026 as an extra test.** Traffic in 2026 is lower than in 2025 (about 440 vs 610 DXB landings per day);
the reasons are outside the scope of this project. The 2026 tracks are about as complete as the 2025 ones,
so these days are a real-world test with a different traffic level. The served model (trained on 2025 only,
never retrained on 2026) scored on 145 days of Jul – Dec 2026:

| | Model MAE | Best simple rule | Improvement |
|---|---|---|---|
| Jul – Dec 2026 (50,978 arrivals) | **1.58** | 2.79 (persistence) | 43 % |

All errors are lower because there was less waiting in 2026 (5.4 extra minutes per arrival on average);
the fair comparison is the improvement over the simple rules, which stays at the 2025 level (42–46 %).

**Live predictions.** The live feed is much coarser than the archive: one position per aircraft every
3 minutes instead of every few seconds, and touchdowns are often not seen. So the live map uses its own
model. It is trained on the archive *thinned to what the live feed would have shown*, computes its inputs
exactly as the live service does, and still learns the precise label from the full archive. A second small
model decides whether an aircraft in the ring is a DXB arrival (and not, say, landing at Sharjah); only those
get a prediction. Simulated on the report days and on 2026:

| Live model (3-min positions) | Model MAE | Best simple rule | DXB arrivals among shown predictions |
|---|---|---|---|
| Report days, Dec 2025 (5,761 arrivals) | **2.82** | 4.50 (persistence) | 99 % |
| Jul – Dec 2026 (46,302 arrivals) | **1.70** | 2.81 (persistence) | 93 % |

These are simulations on archived data. The real live predictions are logged privately on the server and
checked every day against the next day's archive (the "Daily model check" card on the page). First 11 days
of real live use:

| Real live predictions | Model MAE | Best simple rule | Days the model was better |
|---|---|---|---|
| 12 – 22 Dec 2026 (3,103 arrivals) | **2.00** | 3.18 (hour of day) | 11 of 11 |

The improvement (37 %) matches the simulation (37 % on the report days).

**Learning curve** (scored on the selection period): 7 training days 3.39 min, 30 days 2.60, 60 days 2.56,
133 days 2.52. It flattens after about two months, so more of the same kind of data helps little.

**Where it fails, honestly:**
- **Coverage.** The data comes from volunteer receivers. Some months see almost every DXB arrival, others
  only ~25 %. Counting features then undercount traffic. A coverage-degradation experiment (randomly hiding
  aircraft on the report days) shows where the model stops beating the simple rules:

  | Aircraft visible | 100 % | 75 % | 50 % | 25 % |
  |---|---|---|---|---|
  | Model MAE | 2.72 | 3.72 | 4.76 | 5.73 |
  | Persistence | 5.02 | 5.03 | 5.05 | 5.17 |

  The model needs at least ~50 % of the aircraft. Because a lower landing count can also mean less traffic,
  data quality is judged by two checks: enough DXB landings and at least 60 % of arrivals tracked
  completely. The live view shows yesterday's result of these checks.
- **The worst days are the most congested ones.** On the five worst backtest days (12–14 extra min per
  arrival on average) the model still roughly halves the error of the hour-of-day rule, but its absolute
  error is 3–6 min, highest exactly when congestion matters most.
- **Lead time.** The per-flight prediction is made at ring entry, a median of ~17 min before landing.
  The early-warning model has no schedule data, so it cannot see a bank of arrivals that has not
  started yet. Its gain over the time-of-day rule is modest: the warning catches slightly more heavy
  periods with slightly fewer false alarms, not dramatically more.
- **Low visibility.** In the Aug – Nov 2025 backtest the error was 6.0 min when visibility was under 3 miles,
  against 2.1 min at 5 miles or more (best simple rule: 9.2 vs 3.9). This is rare (2.7 % of flights, on 14
  days), and it does not prove that the weather caused it. Adding weather reports (wind, visibility, fog,
  dust, rain) as inputs did not measurably help: 2.23 vs 2.24 min, gain 0.01 [-0.01, 0.02], so they were left
  out. Weather data: [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu), Iowa State University.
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
valid label. A learning curve (models trained on 7 to 133 days) is scored on the selection period.
Hyperparameters were tuned with Optuna (40 trials per model) on the selection period only; tuning improved
selection MAE by about 1–2 %, far less than adding data did.

**Data used.** 520 days were imported (Oct 2024 – Mar 2025, Jul 2025 – Dec 2026). 161 of them are usable,
all from Jul – Dec 2025 (133 train, 17 selection, 11 report). The Oct 2024 – Mar 2025 archive shows near-full
landing counts, but its tracks are sparser: only ~20–28 % of arrivals have a continuous track across the
ring and down to touchdown, so those days fail the 60 % valid-label rule. 2026 days fail the coverage
threshold. Eight days could not be imported on the small server (out of memory) and one archive day does
not exist; they are simply missing.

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
- Live predictions are logged on the server for the daily accuracy check (aircraft address, times,
  predicted minutes). This log is never published and is deleted after 14 days.

## Run it

```bash
pip install -e ".[ml,geo,api,dev]"
airspace-import-adsblol --range 2025-11-01 2025-12-31   # ~4 min and ~15 MB per day
python -m airspace.pipeline refresh            # labels + trajectory cache
python -m airspace.train && python -m airspace.forecast && python -m airspace.train_live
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
  livetrack.py, train_live.py, liveserve.py  live engine, live model, live predictions
  pipeline.py, monitor.py  retraining, gate, registry, monitoring
  api.py, replay.py, web/  service and map
```
