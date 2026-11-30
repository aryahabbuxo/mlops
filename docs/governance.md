# Governance: GreenOps day-ahead forecasts

Team 18, AI252TA (MLOps). Phase 3. Scope: the three champion models, the serving bundle, the API, the
registry, the pipeline and the monitoring around them.

Governance here means: who may change what users see, under which rules, how those rules are enforced
by tools rather than by trust, and how anyone can check afterwards what happened and why. Every policy
below has an enforcement and evidence you can open.

## 1. Roles and accountability

| Role | Responsible for | Cannot do alone |
|---|---|---|
| Model owner | Data, training, gates, registry, drift and performance monitoring, model card | Merge to `main` without the required checks; promote without a recorded reason |
| Platform owner | API, Docker image, CI/CD, deployment, metrics, monitoring stack, access settings | Merge to `main` without the required checks |

**Why:** nothing users will see reaches the live site without passing the same automated checks,
whoever wrote it, so a single mistake cannot slip through unnoticed.

## 2. Change control on `main`

| Policy | Enforced by | Evidence |
|---|---|---|
| Every change reaches `main` through a pull request | GitHub branch protection on `main` | `docs/evidence/phase3/12a_branch_protection.png` |
| A pull request merges only when `lint-and-test`, `model-gates` and `docker-smoke` pass | Required status checks | `12b_branch_status_checks.png`, `13_ci_main_run.png`, `14_ci_pr_run.png` |
| No approval from another account is required; admins may bypass the rules only for an emergency fix, and the bypass shows on the pull request | Branch protection (0 approvals, admins not enforced) | `12a_branch_protection.png` |
| No force pushes, `main` cannot be deleted | Branch protection | Settings > Branches |
| Model and pipeline files have named owners | `.github/CODEOWNERS` | The file |
| Every pull request answers a checklist (tests, gates, no data or secrets, reason for a model change) | `.github/pull_request_template.md` | Any pull request |

**Why:** `main` deploys automatically to the public site. Without these rules, one push could ship an
untested model or a broken image.

## 3. Model promotion policy

A model version may serve users only if all of these hold:

1. It passes the seven quality gates (G1 to G7, decision D11), measured from the model itself.
2. On the same recent days, which neither version was chosen on, it is **better** than the current
   champion (`monitoring/compare.py`; a candidate that is only "within tolerance" is not enough).
3. Its promotion records a reason and an approver as registry tags, with a timestamp. With
   `promote --auto` the approver is recorded as `auto (gates + same-window)`.
4. Promotion needs no human approval once every check above passes (`promote --auto`). A candidate
   that fails any check is refused and the champion stays. Nothing calls `--auto` on a schedule yet:
   the retraining loop registers candidates, and a person or job runs the promote. Rollback stays a
   manual command with a reason; `--auto` never rolls back.
5. Each task is released on its own: a better model ships without waiting for the others, and a worse
   one is refused while its champion stays in service (D19).
6. `--force` is never used, and `--auto` refuses it. A blocked candidate is fixed and registered
   again, or refused.

The previous champion is kept with the alias `previous`, so `registry rollback` restores it in one
command; the rollback records its reason.

**Applied in practice (release v2, 2026-11-25):** sunlight v2 (-3.56% on Jan to Sep 2026) and hub wind
v2 (-0.39%) were promoted with a recorded reason and approver; the calm-day v2 candidate failed G2 and
was 17.64% worse on the same days, so it was refused and v1 stayed in service. A rollback drill on
sunlight (v2 to v1 to v2) is recorded on the version.

**Why:** accuracy alone is not enough (decision D4). A model must be safe, fair across sites, honest
about its scores, and better on the data users see now, and someone must take responsibility for it.

## 4. Versioning policy

| Rule | How |
|---|---|
| A version never changes after registration; only aliases move | MLflow aliases `champion`, `challenger`, `previous` (decision D9) |
| Every version records what made it | Tags: data window, git commit, file SHA-256, metrics, gate result, reason, approver |
| The data window is versioned with the code | `params.yaml` (train and validation dates), tracked by DVC |
| What is deployed is pinned | `dvc.lock` holds the bundle hash; CI and deploy never retrain (D8) |
| A bundle may mix versions, each with its own window | Per-task window and cut-offs in the manifest, checked by G7 (D19, risk R19) |
| The served bundle comes from the registry, not from a training run | `registry materialize` writes `serve/` from the champions |
| The running service says what it runs | `/version`: API version, git commit, model version per task |

**Why we version:** to reproduce any forecast from its exact model and data, to compare models fairly,
to roll back in one command when something goes wrong, and to answer "who changed what, when and why".

## 5. Data policy

| Policy | Enforced by |
|---|---|
| Only public NASA POWER weather; no personal data | Data card; inputs are weather only |
| Raw data and model files live in DVC (DagsHub), never in git | `.gitignore`, DVC stages |
| People who only run the project get read access to the data | DagsHub collaborator roles |
| Every dataset and bundle has a checksum | `dvc.lock`, manifest SHA-256 |

**Why:** no privacy risk, reproducible inputs, and nobody can overwrite the bundle that `main` depends
on by accident.

## 6. Security

| Policy | Enforced by |
|---|---|
| Model files load only trusted types and only if their SHA-256 matches | skops, `bundle.py` (risk R15) |
| Secrets live only in GitHub secrets and git-ignored local config | `.gitignore`, CI secrets |
| The deployed image needs no secrets and runs as a normal user | `Dockerfile` |
| A leaked token is revoked and replaced, and recorded | Risk register R17 |

## 7. Monitoring and incident response

| Signal | Threshold | Action |
|---|---|---|
| Data drift (PSI per input) | WARN 0.10, ALERT 0.25 (D16) | Investigate; on ALERT, check performance |
| Performance drift (monthly error vs persistence) | Model worse than persistence | Retrain candidate on newer data |
| Calm-day alert quality (quarterly PR-AUC) | Below yesterday's flag | Retrain candidate |
| Service health | `/health`, `/ready`, error rate, latency | Roll back the image (revert on `main`) |

Response path: alert, investigate, retrain a candidate, gates, same-window comparison, approval,
promote or refuse; if a live model misbehaves, `registry rollback`, rebuild the bundle, redeploy.

**Why:** a model can fail silently after deployment while every test still passes. Monitoring closes
that gap (risk R8).

## 8. Audit trail

| Question | Answered by |
|---|---|
| Which code is live? | `/version` git commit, GitHub Actions run, image tag |
| Which model is live and why? | Registry tags (reason, approver, gates), `results/registry/history.json`, `/ops.html` |
| Why was a candidate refused? | `results/monitoring/champion_vs_challenger.json`, gate result tag, `docs/decisions.md` D19 |
| What did the model say for a request? | Prediction log and request id |
| Who changed the pipeline? | Git history, pull requests |
| What did the gates and monitors find? | `results/gates/report.json`, `results/monitoring/` |

## 9. Responsible use

GreenOps is an awareness tool: one day ahead, eight sites, simulated devices. The page shows the margin
over "tomorrow = today", the data mode and the model version. It is not for grid, safety or money
decisions (D15, R18).

## 10. Mapping to the NIST AI Risk Management Framework

| Function | What it asks | Where we do it |
|---|---|---|
| Govern | Roles, policies, accountability | Sections 1 to 4, CODEOWNERS, branch protection |
| Map | Context, intended use, risks | Model card, data card, risk register, responsible use (section 9) |
| Measure | Test and track the risks | 7 gates, test suite, drift and performance monitoring |
| Manage | Act on what is measured | Promotion policy, rollback, incident response (section 7) |
