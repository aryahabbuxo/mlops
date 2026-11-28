# Demo script: GreenOps Phase 3

About 12 minutes: slides with two live moments. Two people: **A** presents the slides, **B** drives
the browser and the terminal. The Phase 2 script is in `docs/demo_script_phase2.md`.

Rules: say "outlook", not "prediction"; give the margin, never "accurate"; every number on screen comes
from a file (`docs/evidence/phase3/README.md`).

## Before you start (15 minutes ahead)

| Check | How | Done |
|---|---|---|
| Live forecast page | Open <https://greenops-api-latest.onrender.com> 5 minutes early (free host: cold start about a minute) | |
| Live command center | Open `/ops.html` in a second tab and wait until the map labels show numbers (the first drift check takes a few seconds) | |
| Drift scenarios warm | On `/ops.html`, click Heatwave once, then As observed, so both are cached | |
| Evidently report | Third tab: `/reports/drift_heatwave.html` | |
| Local backup | `$env:PREDICTOR="bundle"; $env:SERVE_DIR="serve"; uvicorn solarwind.serving.app:app --port 8001`, open `http://127.0.0.1:8001/ops.html` | |
| Terminal ready | `cd C:\dev\mlops; .venv\Scripts\Activate.ps1`; run `python -m solarwind.devices.registry status` once so the imports are warm | |
| Recording | `demo_fallback_phase3.mp4` on the desktop, plays | |
| Browser | Zoom 100%, only the demo tabs open, notifications off, charger in | |

## The run

| Time | Who | Show | Say |
|---|---|---|---|
| 0:00 | A | Slide 1, 2 | "Phase 2 shipped a forecast for eight Karnataka sites. Phase 3 is what happens after deployment: how we know it is still right, and what we do when it is not." |
| 1:00 | A | Slide 3, 4 | "Four asks, all live. They form one loop: monitor, retrain, review, release." |
| 2:00 | A | Slide 5 | "Drift means today's data no longer looks like the training data. We compare the same months, Jul to Sep, because weather is seasonal, and score each input with PSI. Bands are fixed in advance: 0.10 warn, 0.25 alert." |
| 3:00 | A | Slide 6 | "We did not plant this: summer 2026 is the hottest in the record. Temperature PSI 0.89 and 0.78. And 2024 and 2025 never went past WARN, so the monitor does not cry wolf." |
| 3:45 | B | **Live**: `/ops.html` → Drift tab → As observed, then **Heatwave** | "A monitor that is always green proves nothing. Here we add 5 degrees: temperature jumps to 8.3, the other inputs do not move. Evidently agrees independently." Open the Evidently tab for 5 seconds. |
| 5:00 | A | Slide 8 | "Drift is not damage. We measure the damage separately: sunlight still beat 'tomorrow = today' in 27 of 33 months, but its error was rising. That is the case to retrain." |
| 5:45 | A | Slide 9, 10 | "We retrained on one more year. v2 was chosen on 2025 and v1 on 2024, so we compare them on the same unseen days, Jan to Sep 2026. Sunlight 3.56% better, hub wind 0.39% better: promoted. The calm-day alert was 17.6% worse: refused." |
| 7:00 | B | **Live**: terminal `python -m solarwind.devices.registry status`, then `python -m solarwind.devices.registry promote --task lowwind --reason "demo" --approved-by "model owner"` | "Two models on v2, the calm-day alert still on v1. If anyone tries to promote the refused version, the registry blocks it. That rule is code, not trust." |
| 8:00 | B | **Live**: `/ops.html` top, then Releases tab | "One screen for the whole pipeline: the briefing is written from live data, the map shows tomorrow's outlook per site, and every release decision is here with its reason and approver." |
| 9:15 | A | Slide 13 | "Monitoring runs without us: Prometheus and Grafana, and a drift check in CI every Monday and on every release." |
| 10:00 | A | Slide 14 | "Governance is enforced by tools. Nothing reaches main without a pull request and three passing checks, and only main can publish and deploy. On a branch, those two jobs are skipped." |
| 11:00 | A | Slide 15, 16 | "Phase 3 closed our biggest open risk, drift, and we added the risks our own changes introduced. The honest limits: small margins, replayed data, retraining started by a person." |
| 11:45 | A | Slide 17 | "Happy to show any part live." |

## If something breaks

| Problem | Do |
|---|---|
| Live page slow or "starting" banner | Say "cold start on the free host", switch to the local copy on port 8001 |
| Map labels say "outlook loading" | Wait 10 seconds; the drift check runs first. Or click Refresh |
| Live site down | Local copy, same views |
| Local server will not start | Play `demo_fallback_phase3.mp4` and narrate |
| Terminal command slow | Say what it shows and point to `06_registry_status.png` and `07_promotion_blocked.png` |

## Questions the evaluator is likely to ask

| Question | Answer |
|---|---|
| How exactly do you measure drift? | PSI per input: split the reference into 10 equal buckets, see where the current days fall, sum (current% minus reference%) times the log of their ratio. Reference is the same months of the training years. |
| Why the same months? | Weather is seasonal. Comparing July with a yearly average flags drift every monsoon, so people learn to ignore the alarm (risk R21). |
| Why these thresholds? | 0.10 and 0.25 are the standard PSI bands, fixed before we saw the results; we did not tune them (D16). |
| Did you keep data for production? | Yes. Everything after the validation year is unseen by the model: 21 months for v1. Jan to Sep 2026 was used by neither version to train or choose, and is where drift and the release review are measured. |
| Why not use October and November 2026? | The weather copy is frozen at 30 Sep 2026 so every number can be reproduced from `dvc.lock`. The monitor works on any window; a weekly fetch of new data is the next step. |
| Why is the heatwave report showing all four columns drifted? | Evidently's test is very sensitive on thousands of rows and the real season is already drifted. Look at the scores: temperature 4.35, the others 0.14 to 0.37. Our PSI shows the induced input clearly. |
| Why not just promote all three v2 models? | Retrained is not the same as better. The calm-day v2 was 17.6% worse on the same days and failed gate G2. Per-task release ships the two better ones and keeps the good alert (D19). |
| Why did the calm-day retrain get worse? | It chose its model on 2025, the weakest calm-day year in the record (PR-AUC 0.37 to 0.53), so it learned from a poor sample. |
| How do you roll back? | `registry rollback --task <task> --reason "..."` puts the previous champion back; we drilled it on sunlight (v2 to v1 to v2) and it is recorded on the version. |
| Who approves a release? | A person runs `promote` with a reason and an approver; both are stored as registry tags with the time. The gates and the same-days check must pass first; `--force` is never used. |
| Why does drift not block the build? | Drift is a signal for people. Blocking deploys on weather would stop good fixes; the seven gates block bad models (risk R22). |
| What is versioned? | The training window (`params.yaml`), data and bundle (DVC, `dvc.lock`), models (MLflow with aliases), code (git), and the running service reports its versions (`/version`, `/ops.html`). |
| What does governance mean here? | Rules enforced by tools: branch protection, required checks, publish only from main, promotion rules in code, an audit trail, mapped to NIST AI RMF (`docs/governance.md`). |

## Rehearsals

Run it twice end to end with a timer. Write down what slipped and fix it before the next run.

| | Date and time | Total | Slowest step | Fix |
|---|---|---|---|---|
| Rehearsal 1 | | | | |
| Rehearsal 2 | | | | |

Record the fallback once: Windows key + Alt + R, run both live moments (drift scenarios, registry
commands, command center), save as `demo_fallback_phase3.mp4`. Do not commit the video.
