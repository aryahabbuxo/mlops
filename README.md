# GreenOps: tomorrow's energy weather

Team 18, AI252TA (Machine Learning Operations), RV College of Engineering. Project name in earlier
documents: SolarWind Advisor.

A day-ahead outlook for **eight Karnataka sites**. Pick a site and a day and see what tomorrow's
weather means for three small devices: a solar lamp, a solar water heater and a small wind
turbine. The forecasts are modest and the page says so; the point of the project is the machinery
around them: tested models, a release gate, a registry, a signed bundle, an API, a container, CI
and a live page.

> **Live demo:** <https://greenops-api-latest.onrender.com> (free host: after 15 idle minutes the first load takes about a minute). Local run: see [Try it](#try-it).
> Awareness only. One day ahead, eight sites, simulated devices. Not for grid, safety or money decisions.

## Try it

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt && python -m pip install -e . --no-deps
dvc pull serve                                         # the pinned model bundle (needs DagsHub access)
PREDICTOR=bundle SERVE_DIR=serve uvicorn solarwind.serving.app:app --port 8000
# PowerShell: $env:PREDICTOR="bundle"; $env:SERVE_DIR="serve"; uvicorn solarwind.serving.app:app --port 8000
```

Open <http://localhost:8000>. Or with Docker (the image carries the bundle, so no pull and no secrets):

```bash
docker build -t greenops-api . && docker run --rm -p 8000:8000 greenops-api
```

Startup loads and checks the models, so allow up to a minute; `/ready` turns true when it is done.
Shareable views: `/#site=gadag&date=2026-03-04`.

## What it forecasts

| Forecast | Sites | Model | Becomes |
|---|---|---|---|
| Tomorrow's sunlight (kWh/m²/day) | Pavagada, Raichur, Kalaburagi, Mysuru | Ridge regression (v2; v1 was gradient boosting) | Lamp hours lit, water temperature and backup need |
| Tomorrow's hub-height wind (m/s) | Chitradurga, Gadag, Koppal, Hassan | Ridge regression (v2) | Turbine energy (kWh/day) |
| A calm day tomorrow (chance and alert) | the four wind sites | Logistic regression (v1) | "Calm day likely" warning |

Weather is real: NASA POWER daily data, 30 Oct 2019 to 30 Sep 2026 (2,528 days per site). Devices
are simulated from published spec sheets (Sun King Home 60 lamp, Giacomini GSUN 200 water heater,
Bergey Excel 10 turbine); every spec value is tagged published, worked out or our choice in
`specs/device_specs.csv`.

**Results**, split by date (train to 2023, validation 2024, test 2025 on; models chosen on validation only):

| Task | Validation | Test | Gain over "tomorrow = today" (validation) |
|---|---|---|---|
| Sunlight (MAE, kWh/m²) | 0.5369 | 0.5751 | 6.3% |
| Hub wind (MAE, m/s) | 0.7305 | 0.6610 | 2.5% |
| Calm-day alert (PR-AUC) | 0.6500 | 0.5600 | beats "yesterday's flag" (0.4992) |

The margins are small and the model card says so. An LSTM (TensorFlow) beat the best sklearn model by
about 3% on validation under a rule fixed in advance, and runs as a shadow beside the champion
(`compare=true`), not as the champion. Reasons are in [docs/decisions.md](docs/decisions.md).

The table above is the v1 training run. In Phase 3 the drift alert led to a retrain on one more year
(train to 2024, validation 2025), and each task was released on its own (D19). Champion and
challenger were scored on the same unseen days, 1 Jan to 30 Sep 2026
(`results/monitoring/champion_vs_challenger.json`):

| Task | v1 | v2 | Change | Released |
|---|---|---|---|---|
| Sunlight (MAE) | 0.6004 | 0.5791 | -3.56% | v2 |
| Hub wind (MAE) | 0.6761 | 0.6735 | -0.39% | v2 |
| Calm-day alert (PR-AUC) | 0.6196 | 0.5103 | -17.64% | v1 kept (v2 failed gate G2) |

## How it fits together

```
NASA POWER ──► dvc repro train_device_models ──► serve/ (models + weather copy + manifest)
                                                    │
        MLflow registry ◄── register (7 quality gates run here) ──┘
        champion / challenger / previous
                                                    │ dvc pull (pinned in dvc.lock)
                                                    ▼
   GitHub Actions: lint+test ► model gates ► docker smoke ► publish ──► container ──► FastAPI ──► web/index.html
```

| Piece | Where |
|---|---|
| Training and baselines | `src/solarwind/devices/train.py`, `pipeline.py` |
| Experiments (leaderboard, LSTM runs) | TensorBoard, `runs/tb` |
| Quality gates G1 to G7 | `src/solarwind/devices/gates.py` |
| Registry (MLflow aliases) | `src/solarwind/devices/registry.py` |
| Bundle (skops files, SHA-256, manifest) | `src/solarwind/devices/bundle.py`, `serve/` |
| Inference, what-if, replay | `src/solarwind/devices/inference.py` |
| API | `src/solarwind/serving/` |
| Front end | `web/index.html` forecast page and `web/ops.html` operations page (one file each, no dependencies) |
| Container and CI | `Dockerfile`, `.github/workflows/ci.yml` |
| Drift (PSI, scenarios, Evidently reports) | `src/solarwind/monitoring/`, `.github/workflows/drift.yml` |
| Metrics, prediction log, ops status | `src/solarwind/serving/monitoring.py`, `ops.py`, `drift_service.py` |
| Local monitoring stack | `docker-compose.yml`, `monitoring/` |

## What makes it production-minded

| Control | What it does | See it |
|---|---|---|
| Date split, validation-only selection | No leakage into the scores; test is reported, never used to choose | `docs/decisions.md` D1 |
| Baselines first | Every model must beat naive, seasonal and persistence | `RESULTS.md` |
| Seven quality gates | Beat persistence, no regression, sane outputs, per-site error, calm-day alert beats yesterday's flag, robustness, honest claims | `python -m solarwind.devices.gates check --serve serve` |
| Registry with rollback | A failing candidate cannot be promoted; the previous champion can be restored | `python -m solarwind.devices.registry status` |
| A bad model is stopped | Three generated bad candidates (shuffled labels, unit bug, inflated claims) are blocked | `gates make-bad`, `tests/devices/test_gates.py` |
| Signed bundle | skops (no arbitrary code on load), SHA-256 for every file and the weather copy, library version check; the service refuses to start on a mismatch | `tests/devices/test_bundle.py` |
| Never a crash on missing weather | A flagged persistence fallback instead of an error | `weather_used.fallback` in the API |
| Reproducibility | One pinned bundle; CI and the image never retrain | `dvc.lock`, `docs/decisions.md` D8 |
| CI gate | The same gate command stops the build on a failure; the image is published only from `main` | `.github/workflows/ci.yml` |
| Honest front end | Shows the data mode, model version, margin over copying today, and reveals what really happened | `web/index.html` |
| Drift monitoring | PSI per input against a seasonal reference, four induced scenarios, monthly error against persistence, Evidently reports, a weekly CI run | `/v1/monitoring/drift`, `docs/decisions.md` D16 to D18 |
| Versioned, per-task release | Retrained versions are compared with the champion on the same unseen days and promoted only if better, with a recorded reason and approver; a worse one is refused | `results/monitoring/champion_vs_challenger.json`, D19 |
| Command center | One page for the whole pipeline: site map with tomorrow's outlook, briefing, drift, releases, gates, performance | `/ops.html` |
| Governance | Roles, branch protection, promotion policy, audit trail, NIST AI RMF mapping | `docs/governance.md` |
| Model risk register | 22 risks with before and after ratings and evidence | `docs/model_risk.md` |

## Reproduce the work

```bash
dvc repro train_device_models                         # train, export serve/, write RESULTS.md
dvc repro quality_gates                               # run the seven gates (results/gates/report.json)
python -m solarwind.devices.registry register         # new versions, gates run and are tagged
python -m solarwind.devices.registry status           # versions, aliases, gate results
python -m solarwind.devices.registry promote          # blocked unless the gates passed
python -m solarwind.devices.registry rollback         # champion back to previous
python -m solarwind.devices.gates make-bad --serve serve --out serve_bad --mode scaled
python -m solarwind.devices.gates check --serve serve_bad     # exits 1: the bad model is stopped
python -m solarwind.devices.lstm                      # LSTM challenger, 5 seeds (TensorFlow)
tensorboard --logdir runs/tb                          # leaderboard and LSTM runs
python -m pytest tests/devices tests/serving -q       # tests
python -m ruff check . && python -m ruff format --check .
```

Do not run a bare `dvc repro`: it would also rebuild the Phase 1 stages (see below), and retrain
`serve/`, which is now built from the registry.

### Monitor, retrain and release (Phase 3)

```bash
dvc repro --single-item monitor                       # drift, performance drift, Evidently reports
python -m solarwind.monitoring.drift check --scenario heatwave        # induce drift
# edit params.yaml (train_end, val_end), then train a candidate into its own folders:
python -m solarwind.devices.train --export serve_v2 --results results/device_models_v2
python -m solarwind.devices.gates check --serve serve_v2 --champion serve
python -m solarwind.monitoring.compare --champion serve --challenger serve_v2   # same days
python -m solarwind.devices.registry register --serve serve_v2 --reason "<why>"
python -m solarwind.devices.registry promote --task sunlight --reason "<why>" --approved-by "<role>"
python -m solarwind.devices.registry promote --auto --reason "<why>"   # no approver: runs the same checks
python -m solarwind.devices.registry materialize --out serve_release --base serve
python -m solarwind.devices.registry export --out results/registry/history.json
```

A promotion is blocked unless the candidate passed the gates **and** is better on the same days; the
release (D19) promoted sunlight and hub wind v2 and refused the calm-day v2.

## API

Base URL is the same origin as the page. Errors are JSON with `detail` and `request_id`.

| Call | Returns |
|---|---|
| `GET /health`, `GET /ready` | liveness; `{"ready": true, "models_loaded": 3}` when the models are loaded |
| `GET /version` | API version, git commit, model version per task |
| `GET /v1/sites`, `GET /v1/devices` | the eight sites; every device spec row with its origin |
| `POST /v1/forecast` | `{site, as_of, perturb{wind_shift_ms, sun_scale}, compare}` gives the next day's outlook, device results, the data mode (`snapshot`, `what-if`, `persistence`) and an optional LSTM shadow |
| `GET /v1/replay?site&start&end` | forecast against actual for each day |
| `GET /v1/monitoring/drift?scenario=` | PSI per input feature and per model output for `none`, `cloudy_monsoon`, `sensor_fault` or `heatwave`, with an overall OK / WARN / ALERT (shape in `web/sample/drift.json`) |
| `GET /v1/ops/status` | one snapshot for the ops page: service counters, served models, data, gates, registry, last drift check, monthly performance, the release review and the quarterly calm-day score (shape in `web/sample/ops_status.json`) |
| `GET /metrics` | Prometheus metrics (not in the OpenAPI schema) |
| `GET /ops.html` | command center built on the calls above: site map with tomorrow's outlook, briefing, needs attention, gates, service, pipeline strip, drift scenarios, registry history, release review, performance |
| `GET /reports/drift_<scenario>.html` | Evidently drift report, when the image was built with `web/reports` pulled |

Status codes: 404 unknown site, 409 date outside 2019-10-30 to 2026-09-30, 422 unknown drift
scenario, 503 models still loading (or a drift check on the stub backend).

## Deployment and branches

Work goes to `phase3` by pull request, and one pull request moves `phase3` to `main`, followed by
the tag `v2.0-phase3` (Phase 2 shipped as `v1.0-phase2`). `main` is protected: changes arrive only by
pull request, and `lint-and-test`, `model-gates` and `docker-smoke` must pass first; force pushes and
deletion are blocked. The workflow's `publish-image` job runs only on `main` or by hand, and pushes the
container image to GHCR; Render (free tier, `deploy/render.md`) runs that image on port 8000; `deploy/cloud-run.md` is the upgrade path. After a publish, redeploy with automatic redeployment on commit using Render Deploy Hook, then Deploy latest reference.
Required GitHub secrets: `DAGSHUB_USER`, `DAGSHUB_TOKEN` (to pull the pinned bundle in CI), and `RENDER_DEPLOY_HOOK` to automate deployment.

## Phase 3: monitoring and operations

### What the service records

- **Prediction log.** Every `POST /v1/forecast` appends one JSON line to `PRED_LOG`
  (default `logs/predictions.jsonl`): time, request id, site, as-of date, model ids, prediction,
  fallback flag, mode and latency. A write failure is logged as a warning and never fails the
  forecast.
- **Prometheus metrics** at `/metrics`: `greenops_requests_total{endpoint,status}`,
  `greenops_request_latency_seconds{endpoint}`, `greenops_forecast_fallback_total{site}`,
  `greenops_prediction{task,site}`, `greenops_model_info{task,version,model_id}`,
  `greenops_drift_psi{feature,scenario}` and `greenops_drift_status{scenario}` (0 OK, 1 WARN,
  2 ALERT). Only API routes are counted, labelled by route template; `/metrics`, `/health`,
  `/ready` and static files are not traffic.
- **Drift.** `/v1/monitoring/drift` runs the numpy PSI from `solarwind.monitoring.drift` on the
  bundle's weather snapshot. Each scenario is computed once per process (about 0.25 s) and cached,
  and every call updates the drift gauges. Evidently is only used offline for the HTML reports; it
  is not in the image.
- **Ops status.** `/v1/ops/status` reads `results/gates/report.json`,
  `results/registry/history.json`, `results/monitoring/performance.csv`,
  `results/monitoring/drift_latest.json`, `results/monitoring/champion_vs_challenger.json` and
  `results/monitoring/performance_lowwind.csv`. Any missing or malformed file gives an empty section,
  never an error. A drift check made in the running process replaces the file's drift result.
  Model versions come from `manifest.champions`, which `registry materialize` writes; a bundle
  trained directly reports `unknown`.
- **Command center.** `/ops.html` shows the status above. On load it also reads `/v1/sites`
  and asks for one day-ahead outlook per site from the last snapshot day (8 forecasts, which appear
  in the counters and the prediction log), runs the "as observed" drift check, and writes the
  briefing and "needs attention" list from those results, never from fixed text. Each scenario
  button calls `/v1/monitoring/drift`, which also updates the drift gauges. It refreshes every
  30 seconds while the tab is visible, and an empty section says so instead of breaking the page.
  The first drift check on a cold start takes a few seconds; open the page a minute before a demo.

Counters, the latency window and the prediction log live in the container, so they reset when
Render restarts the service.

### Local stack

```bash
dvc pull serve                       # the API container mounts serve/ read-only
docker compose up -d                 # api, prometheus, grafana, mlflow, tensorboard
python monitoring/traffic.py         # 200 forecasts so the graphs have data
curl "http://localhost:8000/v1/monitoring/drift?scenario=sensor_fault"
```

| Service | URL | Notes |
|---|---|---|
| API | http://localhost:8000 | real bundle, prediction log in `./logs` |
| Prometheus | http://localhost:9090 | scrapes `api:8000/metrics` every 15 s |
| Grafana | http://localhost:3000 | "GreenOps live" dashboard, anonymous viewing; admin password from `GRAFANA_ADMIN_PASSWORD` (default `admin`) |
| MLflow UI | http://localhost:5001 | the local `mlflow.db` registry |
| TensorBoard | http://localhost:6006 | `runs/tb` |

The dashboard has eight panels: requests per second, p95 latency, error rate, fallbacks, mean
prediction by site, model versions, drift PSI per feature (0.10 and 0.25 lines) and drift status.
The alert rule "Drift ALERT" fires when any scenario's status reaches 2.

### Drift in CI

`.github/workflows/drift.yml` runs on every push to `main`, every Monday at 06:00 UTC, and by hand
with a scenario picker. It pulls the bundle, runs the PSI check, performance drift and the Evidently
reports, writes a PSI table to the run summary and uploads the reports as the `drift-reports`
artifact. It is a separate workflow and `continue-on-error`, so drift never blocks publishing or
deploying; the quality gates do. `docker-smoke` and `publish-image` also pull `web/reports` so the
live site serves the reports.

### Settings

| Variable | Default | Used for |
|---|---|---|
| `PRED_LOG` | `logs/predictions.jsonl` | prediction log path |
| `RESULTS_DIR` | `results` | files read by `/v1/ops/status` |
| `GITHUB_REPOSITORY` | `aryahabbuxo/mlops` | links in `/v1/ops/status` |
| `GRAFANA_ADMIN_PASSWORD` | `admin` | local Grafana admin login |

### Governance in the repository

`.github/CODEOWNERS` names the owner of the models, the training pipeline and the pinned bundle;
`.github/pull_request_template.md` asks every change for tests, gates, no data or secrets, and a
reason for a model change. The policy itself is in [docs/governance.md](docs/governance.md).

## Documents

| File | Content |
|---|---|
| [docs/model_card.md](docs/model_card.md) | What the models do, results, gates, limits |
| [docs/data_card.md](docs/data_card.md) | Source, sites, cleaning, split, limits |
| [docs/model_risk.md](docs/model_risk.md) | Risk register with controls and evidence |
| [docs/decisions.md](docs/decisions.md) | The decisions and why |
| [docs/governance.md](docs/governance.md) | Who may change what, and how a change is approved |
| [docs/evidence/phase3/](docs/evidence/phase3/README.md) | Phase 3 screenshots and every reported number with its source |
| [docs/demo_script.md](docs/demo_script.md) | Phase 3 demo: timings, live moments, backups, likely questions |
| [RESULTS.md](RESULTS.md) | Generated result tables |
| [HANDOFF.md](HANDOFF.md) | Project context and open items from Phase 1 |

## Known limits

- Replay, not live: the weather copy ends on 30 Sep 2026, and NASA POWER publishes with a delay of days.
- NASA POWER is model output, not station measurement.
- Devices are simulations. The heater's certificate lapsed on 10 Apr 2023, so its values are typical collector values.
- The model margins over persistence are small, and the calm-day alert is weaker on 2025 onward than on 2024.
- Drift is measured on the replayed weather copy, not on live data; there is still no live data ingestion (see `docs/model_risk.md`, section 6).
- Service counters and the prediction log reset when the container restarts.

## Phase 1: the data pipeline

Phase 1 built and versioned the data for a state-level model: daily Central Electricity Authority (CEA)
generation reports, India Data Portal history and NASA POWER weather, with a time-based split and a
schema gate (`dvc.yaml` stages `parse_cea`, `build_full_series`, `build_capacity`, `validate_nasa`,
`featurize`, then `baselines`, `train`, `report_features_models`). The Phase 1 models are **not
served**: the Phase 2 product forecasts weather and device output at eight sites (decision D13). Details,
source tables, the licence note and the weather-site simplification are in [HANDOFF.md](HANDOFF.md) and
`docs/nasa_data_notes.md`.

Data lives in DVC (remote on DagsHub) and never in git. Start of work: `git pull`, `dvc pull`. After
changing data: `dvc add` or `dvc repro <stage>`, commit the `.dvc` pointers and `dvc.lock`, then `dvc push`.

## Conventions

Python 3.12, src layout, exact pins in `requirements.txt` (a test checks they match `pyproject.toml`).
Small commits with conventional messages (`feat`, `fix`, `docs`, `test`, `chore`). Settings can be
overridden with `SOLARWIND_*` environment variables. On Windows set `PYTHONIOENCODING=utf-8` for the
CEA scripts.
