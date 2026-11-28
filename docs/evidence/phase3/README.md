# Phase 3 evidence

Screenshots and figures for the Phase 3 brief: induce and detect drift and monitor it, version the
models, a dashboard of the whole pipeline, and governance with justification. Every number below
comes from a file in this repository or the live service; the source is named next to it.

Live service: <https://greenops-api-latest.onrender.com> (forecast) and
<https://greenops-api-latest.onrender.com/ops.html> (command center). Release: tag `v2.1-phase3`.

## Screenshots

| File | Shows | Requirement |
|---|---|---|
| `01_drift_observed.png` | Drift panel, as observed: Jul to Sep 2026 against the same months of 2020 to 2023; T2M ALERT | 1 Drift |
| `02_drift_heatwave.png` | Same panel with the heatwave scenario induced: T2M jumps to 8.27, other inputs unchanged | 1 Drift |
| `03_evidently_report.png` | Independent Evidently report for the heatwave scenario | 1 Drift |
| `04_drift_ci.png` | Drift workflow in GitHub Actions, run by hand with the heatwave scenario; PSI tables in the run summary | 1 Drift |
| `05_grafana.png` | Local Grafana "GreenOps live" dashboard (Prometheus metrics): traffic, p95 latency, errors, fallbacks, versions served (v2, v2, v1), drift status and PSI per input | 1 Drift, 3 Dashboard |
| `05b_grafana_alert.png` | Grafana alert rule "Drift ALERT" firing (PSI above 0.25) | 1 Drift |
| `06_registry_status.png` | Registry: sunlight and hub wind v2 champion with v1 previous; calm day v1 champion, v2 failed the gates | 2 Versioning |
| `07_promotion_blocked.png` | Gate check of the v2 candidate (21 checks pass, calm day G2 fails) and the registry refusing the promotion | 2 Versioning, 4 Governance |
| `08_release_review.png` | Release review: v1 against v2 on the same days, Jan to Sep 2026; 2 promoted, 1 refused | 2 Versioning |
| `09a_mlflow_registry.png` | MLflow registry: three models with their aliases | 2 Versioning |
| `09b_mlflow_lowwind.png` | Calm-day model in MLflow: v1 champion, v2 challenger with its tags (training window, reason, gates failed G2, SHA-256, git commit) | 2 Versioning, 4 Governance |
| `10_command_center.png` | Command center: briefing, site map with tomorrow's outlook, needs attention, gates, live service, versions served | 3 Dashboard |
| `11_kpis_pipeline.png` | Summary cards and the live pipeline strip | 3 Dashboard |
| `12a_branch_protection.png` | Branch protection on `main`: pull request required | 4 Governance |
| `12b_branch_status_checks.png` | Required status checks: `lint-and-test`, `model-gates`, `docker-smoke` | 4 Governance |
| `13_ci_main_run.png` | CI on `main`: all five jobs green, including `publish-image` and `Deploy to Render` | 4 Governance |
| `14_ci_pr_run.png` | CI on a push to `phase3`: checks run, `publish-image` and deploy skipped | 4 Governance |

`05_grafana.png` and `05b_grafana_alert.png` come from the local stack (`docker compose up`, then
`python monitoring/traffic.py` and the four drift scenarios); the dashboard and the alert rule are
defined in `monitoring/`.

## Numbers

### 1. Drift (source: `results/monitoring/drift_latest.json`)

Current window 2026-07-01 to 2026-09-30, reference 2020-07-01 to 2023-09-30 (training days, same
months). Bands: OK below 0.10, WARN from 0.10, ALERT from 0.25 (D16). Overall: **ALERT**.

| Site kind | Input | PSI | Status |
|---|---|---|---|
| solar | sunlight | 0.072 | OK |
| solar | temperature (T2M) | **0.892** | ALERT |
| solar | wind 10 m | 0.353 | ALERT |
| wind | wind 10 m | 0.238 | WARN |
| wind | wind 50 m | 0.258 | ALERT |
| wind | temperature (T2M) | **0.780** | ALERT |
| prediction | sunlight | 0.058 | OK |
| prediction | hub wind | 0.228 | WARN |

- Mean Jul to Sep temperature: 25.9 C in 2026, against 24.3 to 25.6 C in every earlier year (D16).
- Control: 2024 and 2025 reach WARN at most, never ALERT (D16).
- Induced scenarios push their own input to PSI 3.8 to 8.3 (heatwave: T2M 8.27 solar, 8.26 wind); the
  other inputs keep their observed values (`02_drift_heatwave.png`, `04_drift_ci.png`).

### Performance after training (sources: `results/monitoring/performance.csv`, `performance_lowwind.csv`)

| Measure | Value |
|---|---|
| Sunlight months beating "tomorrow = today", Jan 2024 to Sep 2026 | 27 of 33 |
| All regression months beating it (sunlight and hub wind) | 52 of 66 |
| Calm-day quarters beating yesterday's flag | 11 of 11 |
| Calm-day PR-AUC, 2025 quarters | 0.37 to 0.53 (dip) |
| Calm-day PR-AUC, 2026 Q3 | 0.77 against 0.37 for yesterday's flag |

### 2. Versioning (sources: `results/monitoring/champion_vs_challenger.json`, `results/registry/history.json`, `params.yaml`)

v2 window: train to 2024-12-31, validate on 2025. Release review on 2026-01-01 to 2026-09-30, days
neither version was chosen on.

| Model | v1 | v2 | Change | Decision |
|---|---|---|---|---|
| Sunlight (MAE) | 0.6004 (hgb) | 0.5791 (ridge) | -3.56% | promoted |
| Hub wind (MAE) | 0.6761 (ridge) | 0.6735 (ridge) | -0.39% | promoted |
| Calm day (PR-AUC) | 0.6196 (logistic) | 0.5103 (hgb_clf) | -17.64% | refused, also failed G2 (0.4541 vs 0.6500) |

Effect on Jan to Sep 2026 (model error divided by "tomorrow = today"): sunlight 0.939 to **0.906**
(months lost 3 to 0), hub wind 0.955 to **0.951**. Rollback drill: sunlight v2 to v1 to v2, recorded on
the version. Registry: 3 models, 6 versions.

### 3. Dashboard

Command center at `/ops.html`, built on `/v1/ops/status`, `/v1/monitoring/drift`, `/v1/sites` and
`/v1/forecast`. Grafana dashboard with 8 panels and a "Drift ALERT" rule (`monitoring/`).

### 4. Governance (sources: `docs/governance.md`, `results/gates/report.json`, `.github/workflows/`)

| Item | Value |
|---|---|
| Quality gates on the served bundle | 7 of 7 passed, 22 checks |
| Required checks on `main` | `lint-and-test`, `model-gates`, `docker-smoke` |
| Image published and deployed | only from `main` |
| Risks tracked | 22 (`docs/model_risk.md`, version 2) |
| Decisions recorded | D1 to D19 (`docs/decisions.md`) |
| Automated tests | about 390 (`tests/`) |
