# Plan

## Goal

Build a self-operating service that estimates, once per trading session, the probability that NVDA closes higher on the next session. The service:
- runs unattended and validates its data;
- watches for drift and retrains safely behind a quality gate;
- submits each decision exactly once;
- reports its own health and evidence.

## Approach

| Area | Approach |
|---|---|
| Data | A single NVDA daily-bar dataset, validated before every use and versioned with DVC (tags `data-v1`, `data-v2`). |
| Model | CPU-friendly classifiers compared against a simple baseline with past-only walk-forward evaluation. Runs are tracked in MLflow. Promotion only through a fixed quality gate, with fallback to the previous version. |
| Agent | Polls the market API and runs fetch, validate, drift check, predict or abstain, then submit for each event. Persists each decision before sending it and records every action as evidence. |
| Drift | Data drift and performance drift, with thresholds calibrated against each model's own history. Safe mode serves the baseline. Retraining runs in the background behind the same quality gate. |
| Service | A REST API with health, readiness, latest prediction, metrics and agent status. |
| Operations | Docker Compose with memory limits; Prometheus, Grafana and Alertmanager with Slack alerts; GitHub Actions for lint, tests, image build and GHCR publishing. |

## Parts

| Part | Scope | Status |
|---|---|---|
| 1. Data, model and lifecycle | data preparation and validation, DVC snapshots, features and labels, training and evaluation, MLflow tracking, quality gate, model registry with promotion and fallback | Complete, merged |
| 2. Agent, API and deployment | market API client with bounded retries, idempotent submissions, evidence outbox, drift detection, safe mode, background retraining, REST endpoints, metrics, Docker image and Compose, contract mock | Complete, merged |
| 3. Monitoring, CI/CD and documentation | Prometheus alert rules, Alertmanager to Slack, Grafana dashboard, CI/CD to GHCR, branch protection, README, decisions, submission files | Complete, in review |
| Deployment | Published image run on a Docker host, linked from the README | In progress |
| Bonus | Kubernetes deployment | Planned |

## Submission steps

1. Merge Part 3. CI then publishes the image to GHCR.
2. Record the final commit SHA and the published image digest in `submission.json`.
3. Complete `challenge.md` with the individual exercise issued during the lab.
4. Deploy the published image and link the deployment from the README.
5. Run in replay mode against the instructor session. Credentials are supplied by the instructor at test time and are never stored in the repository.
6. Run `python scripts/check_submission.py` and confirm every check passes.

## Working method

- Each step is implemented, tested and committed on its own, on a feature branch, and merged through a pull request.
- `main` is protected: it requires pull requests and passing CI checks, and blocks force pushes and deletion.
- Thresholds are frozen in code; secrets live only in the environment.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Next-day direction is close to random | models are judged against a baseline, and promotion requires beating it |
| Bad or shifted data appears without warning | validation and drift checks run on every event; safe mode serves the baseline |
| Transient API failures | bounded retries within the deadline; payloads persisted before sending |
| Limited machine resources | memory limits on every container; optional services behind Compose profiles |

This plan is updated as the work progresses.
