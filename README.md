# NVDA Market Intelligence

A self-operating MLOps service that estimates, once per trading session, the probability that NVIDIA (NVDA) closes higher on the next session.

The service runs unattended:
- it polls a market API for each new session and validates the data;
- it watches for drift and predicts or explicitly abstains;
- it submits each decision exactly once;
- it retrains itself behind a quality gate;
- it exposes health, readiness, status and Prometheus metrics.

Every action it takes is recorded as evidence.

| | |
|---|---|
| Roll number | `21I-0645` |
| Target | `probability_up` = P(next close > current close). Direction is `UP` only when `probability_up > 0.5`; ties are `DOWN`. |
| Modes | `offline` (local CSV only, no network) and `replay` (polls the instructor market API and submits automatically) |
| Stack | Python 3.10, FastAPI, scikit-learn, SQLite, DVC, MLflow, Docker Compose, Prometheus, Grafana, Alertmanager, GitHub Actions |

This is a simulated research service and not investment advice.

---

## Contents

1. [Architecture](#architecture)
2. [Repository layout](#repository-layout)
3. [Quick start](#quick-start)
4. [Configuration](#configuration)
5. [REST API](#rest-api)
6. [Agent workflow](#agent-workflow)
7. [Data and versioning](#data-and-versioning)
8. [Model, evaluation and promotion](#model-evaluation-and-promotion)
9. [Drift detection and retraining](#drift-detection-and-retraining)
10. [Idempotent submission and evidence](#idempotent-submission-and-evidence)
11. [Metrics](#metrics)
12. [Monitoring and alerting](#monitoring-and-alerting)
13. [CI/CD](#cicd)
14. [Deployment](#deployment)
15. [Testing](#testing)
16. [Security](#security)
17. [Project documents](#project-documents)

---

## Architecture

```
              Instructor market API  (replay mode)  /  bundled contract mock
                     |  GET /v1/session, /v1/bars        ^  POST /v1/predictions
                     v                                   |  POST /v1/agent-events
 +-------------------------------------------------------------------------------+
 | app container  (FastAPI, port 8000)                                           |
 |                                                                               |
 |  Agent loop:  FETCH -> VALIDATE -> DRIFT_CHECK -> PREDICT / ABSTAIN           |
 |               -> persist decision -> SUBMIT -> evidence outbox                |
 |                         |                                                     |
 |                         +--> background retrain -> quality gate -> promote    |
 |                                                                               |
 |  data.py      validation and canonical hashing                                |
 |  features.py  past-only features and labels                                   |
 |  model.py     baseline, candidates, walk-forward evaluation                   |
 |  drift.py     calibrated data and performance drift, alert life cycle         |
 |  gate.py      promotion checks          registry.py  versioned model files    |
 |  store.py     SQLite decisions, history, evidence outbox, JSONL logs          |
 |  client.py    authenticated market client with bounded retries                |
 |  api.py       /health /ready /prediction/latest /metrics /agent/status        |
 +-----------+--------------------+--------------------+-------------------------+
             |                    |                    |
       volume: evidence     volume: models       volume: mlflow
             |
   /metrics  v
 Prometheus ----> Alertmanager ----> Slack
     |
     +--------> Grafana dashboard
```

The agent starts automatically when the container starts. Offline and replay use the same image and the same code path; the mode is chosen only by configuration.

---

## Repository layout

```
src/nvda/                  service package
  agent.py                 event loop, safe mode, background retraining, evidence outbox
  api.py                   FastAPI application and the five service endpoints
  cli.py                   prepare-data, evaluate and train commands
  client.py                market API client (auth, retries, deadlines)
  config.py                runtime settings from the environment
  data.py                  bar validation, canonical SHA-256
  drift.py                 drift reference, calibration, detection, alert tracker
  features.py              feature and label construction
  gate.py                  promotion quality gate
  lifecycle.py             train -> gate -> register -> promote
  metrics.py               Prometheus metrics
  model.py                 baseline, candidate models, walk-forward evaluation
  policy.py                frozen thresholds and constants
  registry.py              file-based model registry with atomic pointer and fallback
  store.py                 SQLite store and JSONL evidence logs
  tracking.py              MLflow logging
mock/market_mock.py        contract mock of the instructor market API
scripts/
  calibrate_drift.py       replay study for drift false alarms and detection delay
  drive_mock.py            releases mock events at a steady pace with optional scenarios
  check_submission.py      read-only submission checklist
tests/                     pytest suite
monitoring/                Prometheus, Alertmanager and Grafana configuration
data/                      DVC pointer for the NVDA dataset
dvc-store/                 in-repository DVC remote
evidence/                  data manifest, model manifest, drift calibration, monitoring check
.github/workflows/ci.yml   CI/CD pipeline
compose.yaml               app, optional MLflow server, optional mock
compose.monitoring.yaml    Prometheus, Alertmanager, Grafana
Dockerfile                 application image (non-root)
Makefile, tasks.ps1        task shortcuts (Linux/macOS and Windows)
PLAN.md, DECISIONS.md      plan and design decisions
challenge.md               individual engineering exercise
prompts.jsonl              assistant prompt log
submission.json            submission metadata
```

---

## Quick start

### Prerequisites

- Docker with Docker Compose v2
- Python 3.10 and `pip install -r requirements-dev.txt`, only for local development, tests and DVC
- On Windows, `tasks.ps1` replaces `make`

### 1. Get the data

```bash
dvc pull            # restores data/nvda.csv from the in-repository DVC remote
```

### 2. Run offline (no credentials, no network)

```bash
cp .env.example .env          # DATA_MODE=offline
docker compose up --build -d
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

`/ready` returns `503` until a model is loaded. On first start the model is trained from the dataset in the background, and it is kept in the `models` volume for later starts.

### 3. Run in replay mode (instructor session)

Set the instructor-supplied values in `.env`:

```dotenv
DATA_MODE=replay
MARKET_API_URL=<base URL, without /v1>
MARKET_API_TOKEN=<bearer token>
SESSION_ID=<session id>
```

Then start the same stack:

```bash
docker compose up --build -d
```

The agent starts polling immediately and submits each decision automatically. If any of the three credentials is missing, the service refuses to start with a message that names the missing setting.

### 4. Local end-to-end demo with the mock market API

The mock implements the documented contract: sessions, bars, prediction and evidence receipts, injected HTTP faults and malformed bars. It lets you run the whole flow without instructor credentials.

```bash
cp .env.mock.example .env.mock
python -m nvda.cli prepare-data --raw <path/to/all_stocks_5yr.csv> --out data/nvda_v1.csv --end 2017-06-30
docker compose --env-file .env.mock --profile mock up --build -d
python scripts/drive_mock.py --events 60 --interval 10 --scenario 8:null_close --scenario 20:vol_shift:6
```

`drive_mock.py` releases one event per interval. Scenarios take the form `EVENT_NUMBER:NAME`:

| Scenario | Effect |
|---|---|
| `null_close`, `duplicate_date`, `negative_volume`, `bad_ohlc` | malformed latest bar (data-quality failure) |
| `repair_previous` | a past bar is corrected in a later snapshot |
| `vol_shift:<x>`, `volume_shift:<x>`, `return_shift:<x>` | distribution shift from that event onward |

### 5. Add monitoring

```bash
docker compose -f compose.yaml -f compose.monitoring.yaml --profile monitoring up -d
# together with the mock:
docker compose --env-file .env.mock -f compose.yaml -f compose.monitoring.yaml \
  --profile mock --profile monitoring up -d
```

| Service | URL |
|---|---|
| Service API | http://localhost:8000 |
| Mock market API | http://localhost:8001 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000 (dashboard "NVDA Market Intelligence") |
| MLflow (profile `tracking`) | http://localhost:5000 |

### 6. Stop

```bash
docker compose down           # named volumes (evidence, models, mlflow) are kept
```

### Task shortcuts

| Make | PowerShell | Action |
|---|---|---|
| `make up` / `make down` | `.\tasks.ps1 up` / `down` | start or stop the stack |
| `make test` | `.\tasks.ps1 test` | run the test suite inside the application image |
| `make train` | `.\tasks.ps1 train` | train a candidate through the quality gate inside the image |
| `make test-local`, `make train-local`, `make lint` | `.\tasks.ps1 test-local`, `train-local`, `lint` | the same, in the local virtual environment |

---

## Configuration

All runtime settings come from environment variables, usually through `.env`. Templates are provided in `.env.example` and `.env.mock.example`.

| Variable | Purpose |
|---|---|
| `ROLL_NO` | student roll number sent with every record |
| `DATA_MODE` | `offline` or `replay` |
| `DATASET_PATH` | development CSV inside the container |
| `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` | instructor API access; required in replay mode only |
| `POLL_SECONDS` | polling interval while waiting for events |
| `BARS_LIMIT` | number of bars requested per snapshot |
| `EVIDENCE_PATH`, `MODELS_PATH` | locations of the evidence store and the model registry |
| `MLFLOW_TRACKING_URI` | MLflow backend (local SQLite by default, or the `tracking` profile server) |
| `SLACK_WEBHOOK_URL` | Slack incoming webhook, read only by Alertmanager |

Compose-level variables: `ENV_FILE` selects the env file, `DEV_DATASET` the dataset mounted into the app, `MOCK_REPLAY_CSV` the bars the mock replays, and `GRAFANA_ADMIN_PASSWORD` the Grafana admin password.

Model, drift and gate thresholds are **not** configurable. They are frozen constants in `src/nvda/policy.py`, and the settings class has no field for them, so no environment variable can change them.

---

## REST API

All endpoints are served on port `8000`.

| Endpoint | Success response | Notes |
|---|---|---|
| `GET /health` | `200 {"status": "ok", "roll_no": ...}` | liveness; available as soon as the process runs |
| `GET /ready` | `200 {"ready": true, "model_version": ...}` | `503` until a model is loaded |
| `GET /prediction/latest` | the last prediction envelope | `404` before the first decision |
| `GET /metrics` | Prometheus text format | see [Metrics](#metrics) |
| `GET /agent/status` | `{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id, safe_mode}` | kept across restarts |

Agent states: `STARTING`, `OFFLINE`, `WAITING`, `IDLE`, `PROCESSING`, `FINISHED`, `ERROR`.

---

## Agent workflow

For every new event the agent runs the following steps. Each step is written to `agent_events.jsonl` and queued for delivery to `/v1/agent-events`.

1. **FETCH**: read the session and the authoritative bar snapshot, and check that the snapshot belongs to the announced event.
2. **VALIDATE**: check schema, types, dates, OHLC consistency and volume. Malformed rows are dropped, never repaired, and counted as validation failures. Clean rows are merged into the local history, where the latest snapshot wins.
3. **DRIFT_CHECK**: compare recent data with the serving model's reference and score matured forecasts. See [Drift detection](#drift-detection-and-retraining).
4. **RETRAIN_REQUESTED / TRAIN / QUALITY_CHECK / PROMOTE / REJECT**: when drift is confirmed, a retrain runs in a background thread while polling continues.
5. **PREDICT** or **ABSTAIN**: build the prediction envelope.
   - With clean data the agent always predicts: from the model normally, or from the baseline in safe mode.
   - It abstains only with an explicit reason: `INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE` or `DRIFT_UNSAFE`.
6. **SUBMIT**: persist the envelope, then send it. See [Idempotent submission](#idempotent-submission-and-evidence).

Steps are isolated from each other. If drift checking or retraining fails, the failure is recorded and the prediction is still made and submitted.

---

## Data and versioning

- **Source:** the multi-ticker `all_stocks_5yr.csv`, filtered to `Name == NVDA` and reduced to `date, open, high, low, close, volume` with `python -m nvda.cli prepare-data`. The raw file is never committed.
- **Versioning:** DVC with an in-repository remote (`dvc-store/`), so no credentials are needed. Two snapshots are tagged in git:

| Snapshot | Git tag | Coverage |
|---|---|---|
| v1 | `data-v1` | history up to mid-2017 |
| v2 | `data-v2` | full five-year history |

- **Integrity:** each snapshot has a file hash and a canonical SHA-256 of the validated rows, recorded in `evidence/data_manifest.json` and in every model manifest.

Restore a snapshot:

```bash
dvc pull                                                              # current snapshot
git checkout data-v1 -- data/nvda.csv.dvc && dvc checkout data/nvda.csv   # an earlier snapshot
```

---

## Model, evaluation and promotion

- **Features** use past information only: returns, volatility, range and volume statistics over trailing windows. The label is whether the next close is strictly higher. Tests assert that no feature uses future rows.
- **Baseline:** the recent frequency of up-days, clipped to a safe range. It is always available and needs no model.
- **Candidates:** a regularised logistic regression and a gradient-boosting classifier, blended with the baseline. The blend weight is chosen on validation data.
- **Evaluation:** walk-forward cross-validation with a gap between train and test, scored by Brier score, log loss and AUC, plus a final out-of-time holdout. Runs are logged to MLflow with parameters, metrics, the data version and the model artefact.
- **Quality gate** (`gate.py`). A candidate is promoted only if all of these pass:
  1. it has enough labelled training rows;
  2. its training cutoff is not after the decision's `as_of`;
  3. all its probabilities are valid;
  4. it is not worse than the baseline on the holdout;
  5. it is not worse than the current model on unseen rows.
- **Registry** (`registry.py`). Each version is stored with a manifest: data hashes, gate results, drift reference, MLflow run id and model hash.
  - The current-model pointer is swapped atomically.
  - The model file's SHA-256 is verified on load.
  - If the current version cannot be loaded, the previous valid version is used instead.

Train manually and export the manifest as evidence:

```bash
python -m nvda.cli train --data data/nvda.csv --data-tag data-v2 \
  --export-manifest evidence/model_manifest.json
```

---

## Drift detection and retraining

Three situations are handled separately:

| Situation | Detected by | Response |
|---|---|---|
| Malformed data | validation | counted as a data-quality failure; abstain `INVALID_DATA` if the latest bar is invalid. Never treated as drift. |
| Data drift | `drift.py` distribution checks | safe mode and a retrain request |
| Performance drift | rolling Brier score of the model against the baseline on matured outcomes | safe mode and a retrain request |

**Reference.** Each model stores a drift reference built from the last sessions of its own training data. The reference is refreshed whenever a new model is promoted.

**Monitored series.** Mean return, volatility and volume, each compared with the reference.

**Two detection tiers:**
- **Standard tier:** a sustained change must be both statistically significant (Kolmogorov–Smirnov test) and practically large (effect size above threshold).
- **Fast tier:** a violent shock on a short window is judged on effect size alone.

**Calibrated thresholds.** Effect-size thresholds are not hand-set. They are measured for each model by replaying that model's own history, and set to a fixed safety margin above the largest natural fluctuation, never below a fixed floor. The performance-drift threshold is calibrated the same way from out-of-fold forecasts. The margins, floors and windows are frozen in `policy.py`. `scripts/calibrate_drift.py` reproduces the study and writes `evidence/drift_calibration.json`.

**Alert life cycle:**
1. A signal must repeat on consecutive events before drift is declared.
2. While drift persists, repeated alerts and retries are spaced by a cooldown.
3. An episode closes after a run of quiet events.
4. Alerts are muted for a short period after a promotion.

**Safe mode.** While a drift episode is open:
- the agent serves the baseline probability and never abstains on clean data;
- the model keeps being scored in the shadow;
- `nvda_safe_mode` and `nvda_drift_detected` are set.

**Retraining:**
1. A retrain starts only when there are enough labelled rows and enough matured outcomes after the change. Otherwise the request is recorded as blocked and retried later.
2. Training runs in a background thread, so polling and submissions continue.
3. Training data is restricted to rows whose labels are known at the event's `as_of`, so no future information is used.
4. The candidate passes through the same quality gate:
   - if it is promoted, it serves immediately, the drift reference is refreshed and safe mode ends;
   - if it is rejected, the current model stays and safe mode remains active.

---

## Idempotent submission and evidence

- **Persist before send.** The complete prediction envelope is stored in SQLite as `PENDING` before any HTTP request. The first payload for an event is final and is never re-decided.
- **Identical retries.** A retry, including one after a restart, resends exactly the stored payload. An event is marked `ACCEPTED` only when a receipt comes back.
- **Bounded retries.** Only `429`, `503` and network errors are retried, honouring `Retry-After` and never past the event deadline. `401`, `403`, `409` and `422` are recorded and not retried. `MISSED` is never sent.
- **Evidence outbox.** Agent events are queued in SQLite and delivered by a separate worker, so evidence delivery never delays a prediction.
- **Local logs** in the `evidence` volume:
  - `predictions.jsonl`: every submission attempt with its HTTP status;
  - `agent_events.jsonl`: every agent action;
  - `agent_receipts.jsonl`: every evidence receipt.
- **Restart safety.** Decisions, receipts, the drift episode and the agent status are restored from the store after a restart.

---

## Metrics

Exposed at `GET /metrics` and defined in `src/nvda/metrics.py`.

| Metric | Type | Description |
|---|---|---|
| `nvda_predictions_total{status}` | counter | accepted records by status (`PREDICTED`, `ABSTAINED`) |
| `nvda_data_validation_failures_total` | counter | bars rejected by validation |
| `nvda_drift_detected` | gauge | `1` while a drift episode is open |
| `nvda_model_retrains_total{outcome}` | counter | retrains by outcome (`promoted`, `rejected`, `failed`) |
| `nvda_prediction_latency_seconds` | histogram | event processing time |
| `nvda_submission_failures_total` | counter | prediction submissions that failed |
| `nvda_safe_mode` | gauge | `1` while the baseline is served |
| `nvda_retrain_blocked_total` | counter | retrain requests waiting for enough evidence |
| `nvda_drift_effect{series}` | gauge | latest drift effect size per series |
| `nvda_drift_pvalue{series}` | gauge | latest KS p-value per series |
| `nvda_rolling_brier_excess` | gauge | rolling model Brier minus baseline Brier |
| `nvda_model_info{version}` | gauge | serving model version |
| `nvda_last_event_timestamp` | gauge | time of the last processed event |
| `nvda_evidence_pending` | gauge | evidence records awaiting delivery |

---

## Monitoring and alerting

- **Prometheus** scrapes `app:8000/metrics` and evaluates the rules in `monitoring/prometheus/alerts.yml`:

| Alert | Condition |
|---|---|
| `NvdaDataValidationFailures` | new validation failures |
| `NvdaDriftDetected` | a drift episode is open |
| `NvdaSubmissionFailures` | new submission failures |
| `NvdaAppDown` | the app cannot be scraped |
| `NvdaSafeModeActive` | safe mode has stayed on |
| `NvdaRetrainFailed` | a retrain failed |
| `NvdaNoRecentEvents` | no new event for a while after events were seen |

- **Alertmanager** sends firing and resolved alerts to Slack. The webhook is read from `SLACK_WEBHOOK_URL` at container start-up, written to a private file inside the container and referenced through `api_url_file`. It is never stored in the repository.
- **Grafana** is provisioned automatically with the Prometheus data source and the "NVDA Market Intelligence" dashboard, which shows:
  - predictions by status and latency percentiles;
  - drift and safe-mode state over time, and drift effects per series;
  - rolling Brier excess;
  - validation and submission failures;
  - retrains by outcome, the serving model version and pending evidence.

Details are in [`monitoring/README.md`](monitoring/README.md). A recorded live check is in `evidence/monitoring_check.json`.

---

## CI/CD

The workflow is `.github/workflows/ci.yml`.

| Job | Runs on | Steps |
|---|---|---|
| `test` | every push and every pull request to `main` | install dependencies, `ruff check` (read-only), `pytest` |
| `docker-build` | after `test` | build the application image |
| `publish` | pushes to `main` and `v*` tags | build and push to GHCR as `ghcr.io/<owner>/nvda-21i-0645`, tagged with the commit SHA, `latest` and the semantic version |

Publishing uses the built-in `GITHUB_TOKEN`; no registry secrets are stored. The `main` branch is protected:
- changes arrive through pull requests;
- the `test` and `docker-build` checks must pass;
- force pushes and branch deletion are blocked.

---

## Deployment

The CI pipeline publishes the application image to the GitHub Container Registry on every merge to `main` and every `v*` tag:

```
ghcr.io/abdullah009-nexus/nvda-21i-0645:<commit-sha | latest | version>
```

Run the published image on any Docker host. It needs an env file (see [Configuration](#configuration)), the dataset for the first model, and two volumes for state:

```bash
docker run -d --name nvda --restart unless-stopped --memory 768m -p 8000:8000   --env-file .env   -v nvda-evidence:/evidence -v nvda-models:/models   -v "$PWD/data/nvda.csv":/data/nvda.csv:ro   ghcr.io/abdullah009-nexus/nvda-21i-0645:latest
```

Operating notes:
- Run exactly **one** replica. Decisions are stored in a single-writer SQLite database in the `evidence` volume, so two instances must not share it.
- Keep the `evidence` and `models` volumes across upgrades. Receipts, the drift episode and the serving model are restored from them on restart.
- Verify a deployment with `GET /health` (liveness), `GET /ready` (model loaded) and `GET /agent/status` (state, last event and receipt).
- To add monitoring on the same host, use `compose.monitoring.yaml` as described in [Quick start](#5-add-monitoring).

## Testing

```bash
make test-local                       # or: python -m pytest
python -m pytest -m "slow or not slow"    # include the slow retraining scenarios
make test                             # run the suite inside the application image
```

| Test module | Covers |
|---|---|
| `test_data_quality.py` | validation rules and canonical hashing |
| `test_leakage.py` | past-only features and label cutoffs |
| `test_model.py` | baseline, candidates and walk-forward evaluation |
| `test_promotion.py` | quality gate, registry, promotion and fallback |
| `test_tracking.py` | MLflow logging |
| `test_idempotence.py` | persist-before-send, identical retries, retry policy, token scrubbing |
| `test_drift.py` | reference, calibration, detection tiers and alert life cycle |
| `test_agent_e2e.py` | full agent flow against the mock: predict, abstain, retry, restart, drift, retrain, reject |
| `test_api_contract.py` | the five endpoints and their status codes |
| `test_config.py` | offline without credentials, replay validation, frozen thresholds |
| `test_mock_contract.py` | the mock's conformance to the market API contract |
| `test_smoke.py` | package import and basic wiring |

Tests that need `data/nvda.csv` are skipped when the dataset has not been pulled, as in CI.

Check the submission bundle:

```bash
python scripts/check_submission.py
```

---

## Security

- The bearer token, `.env` files and the Slack webhook are never committed or logged. Token values are scrubbed from errors and logs.
- Offline mode starts without any credentials and makes no network calls.
- Containers run as a non-root user, and every container has a memory limit.
- CI has read-only repository permissions; only the publish job can write packages.

---

## Project documents

| File | Content |
|---|---|
| [`PLAN.md`](PLAN.md) | plan, parts and progress |
| [`DECISIONS.md`](DECISIONS.md) | design decisions with evidence and rejected alternatives |
| [`challenge.md`](challenge.md) | individual engineering exercise |
| [`prompts.jsonl`](prompts.jsonl) | assistant prompt log |
| [`submission.json`](submission.json) | submission metadata |
| [`monitoring/README.md`](monitoring/README.md) | monitoring stack details |
