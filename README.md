# NVDA Market Intelligence

A self-operating service that estimates, once per trading session, the probability that NVDA closes higher on the next session (`probability_up`). A session is UP only if the next close is strictly higher; ties are DOWN. The service validates its data, checks for drift, falls back to a baseline forecast when it should, retrains in the background, and records everything it does.

This is a simulated research service. It is not investment advice, and next-day direction is close to random (see [Limitations](#limitations)).

## Architecture

```
                       instructor / mock market API (replay mode only)
                                   |  ^
                      poll bars,   |  |  POST /v1/predictions
                      session      v  |  POST /v1/agent-events
   +------------------------------------------------------------------+
   | app container (FastAPI, port 8000)                               |
   |                                                                  |
   |  Agent loop: FETCH -> VALIDATE -> DRIFT_CHECK -> (RETRAIN) ->    |
   |              PREDICT / ABSTAIN -> persist -> SUBMIT              |
   |        |            |             |               |              |
   |   data.py      drift.py       model.py /       store.py (SQLite) |
   |  validation   KS + effect     registry.py      decisions,       |
   |               size, tracker   gate.py          evidence outbox  |
   |                               lifecycle.py                      |
   |  REST: /health /ready /prediction/latest /metrics /agent/status |
   +--------+-------------------+-------------------+----------------+
            |                   |                   |
      volume: evidence    volume: models      volume: mlflow
      (jsonl logs,        (model files,       (sqlite tracking
       state.db)           current.json)       store, artifacts)
```

Offline mode uses only the local CSV and never contacts a network API. Replay mode starts the polling agent automatically when the container starts. The mode is a configuration-only switch (`DATA_MODE`).

## Quick start

Requirements: Docker with Compose. Windows: call `docker.exe` if a plain `docker` shim shadows it.

### Offline (development CSV only)

```bash
dvc pull                       # fetch data/nvda.csv from the in-repo DVC store
cp .env.example .env           # DATA_MODE=offline needs no credentials
docker compose up --build -d
curl http://localhost:8000/ready
```

The model is loaded from the `models` volume or trained from the CSV in the background, so `/ready` returns 503 until it is available.

### Replay (instructor session)

Put the instructor-supplied `ROLL_NO`, `MARKET_API_URL` (base URL, without `/v1`), `MARKET_API_TOKEN` and `SESSION_ID` in `.env`, set `DATA_MODE=replay`, and run the same command:

```bash
docker compose up --build -d
```

Replay refuses to start, with a clear message, if any of the three credentials is missing. `.env` is git-ignored and must never be committed.

### Local demo against the bundled mock market API

The mock reproduces the documented contract (events, snapshots, receipts, injected faults and malformed bars). No credentials are needed.

```bash
cp .env.mock.example .env.mock
python -m nvda.cli prepare-data --raw <all_stocks_5yr.csv> --out data/nvda_v1.csv --end 2017-06-30
docker compose --env-file .env.mock --profile mock up --build -d
python scripts/drive_mock.py --events 60 --interval 3 --scenario 8:null_close --scenario 20:vol_shift:5
```

`scripts/drive_mock.py` releases events on the mock at a steady pace. Scenarios are `EVENT_NUMBER:NAME`, where `NAME` is one of `null_close`, `duplicate_date`, `negative_volume`, `bad_ohlc`, `repair_previous`, `vol_shift:<x>`, `volume_shift:<x>`, `return_shift:<x>`. Run `pip install requests` first if the script cannot import it.

Run only one stack at a time on a small machine. Stop it with `docker compose down` (named volumes are kept).

### Windows equivalents

`make` is not required on Windows; `tasks.ps1` mirrors the Makefile:

| Makefile | PowerShell |
|---|---|
| `make up` | `.\tasks.ps1 up` |
| `make down` | `.\tasks.ps1 down` |
| `make test` | `.\tasks.ps1 test` |
| `make train` | `.\tasks.ps1 train` |
| `make test-local`, `make train-local`, `make lint` | `.\tasks.ps1 test-local`, `train-local`, `lint` |

`tasks.ps1` calls Docker Desktop's `docker.exe` by a fixed per-user path; edit the `$docker` variable inside the script on another machine.

## Endpoints

All on port 8000 (`src/nvda/api.py`).

| Endpoint | Response |
|---|---|
| `GET /health` | 200 `{status: "ok", roll_no}` while the process is alive |
| `GET /ready` | 200 `{ready: true, model_version}` when a model is loaded, otherwise 503 |
| `GET /prediction/latest` | the last attempted prediction envelope, or 404 before the first attempt |
| `GET /metrics` | Prometheus text exposition |
| `GET /agent/status` | `{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}` |

Agent `state` values: `STARTING`, `OFFLINE`, `WAITING`, `IDLE`, `PROCESSING`, `FINISHED`, `ERROR`.

## Metrics

Defined in `src/nvda/metrics.py`. Labelled series exist before the first event.

| Metric | Type | Meaning |
|---|---|---|
| `nvda_predictions_total{status}` | counter | accepted records, `PREDICTED` or `ABSTAINED` |
| `nvda_data_validation_failures_total` | counter | bars rejected by validation |
| `nvda_drift_detected` | gauge | 1 while a drift episode is open |
| `nvda_model_retrains_total{outcome}` | counter | `promoted`, `rejected` or `failed` |
| `nvda_prediction_latency_seconds` | histogram | event processing time, excluding polling |
| `nvda_submission_failures_total` | counter | prediction submissions that failed |
| `nvda_safe_mode` | gauge | 1 while the baseline is served |
| `nvda_retrain_blocked_total` | counter | retrain requests held back by the data guard |
| `nvda_drift_effect{series}` | gauge | latest standard-window effect size |
| `nvda_drift_pvalue{series}` | gauge | latest standard-window KS p-value |
| `nvda_rolling_brier_excess` | gauge | rolling model Brier minus baseline Brier |
| `nvda_model_info{version}` | gauge | serving model version |
| `nvda_last_event_timestamp` | gauge | Unix time of the last event |
| `nvda_evidence_pending` | gauge | evidence waiting for delivery |

`series` is one of `return_mean`, `volatility`, `volume`.

## Agent behaviour

Written from `src/nvda/agent.py`.

**Per event** the agent fetches the authoritative snapshot, checks that the event identity matches the poll (a mismatch is discarded and re-polled), validates the bars, merges clean bars into its history, checks drift, requests retraining if warranted, then builds a prediction or an explicit abstention and submits it. Each step is isolated: a failure in drift or retraining is recorded as evidence and the decision still goes out. Trace actions written to `agent_events.jsonl`: `FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`.

**Validation.** Malformed bars are dropped, never repaired, and counted in `nvda_data_validation_failures_total`. They are a data-quality failure, not drift. If the latest bar is invalid the agent abstains with `INVALID_DATA`.

**Idempotent submission.** The full envelope is saved to SQLite as `PENDING` before any HTTP call, and the first payload for an event is never replaced. Retries (and retries after a restart) resend the stored bytes; only a receipt marks the event `ACCEPTED`, and an accepted event is never re-decided. Only 429, 503 and network errors are retried (honouring `Retry-After`, never past the deadline). 401, 403, 409 and 422 are recorded and not retried. `MISSED` is never sent. Every attempt is one line in `predictions.jsonl`; the bearer token is never logged.

**Evidence outbox.** Operational evidence for `/v1/agent-events` is queued in SQLite and delivered by a separate worker, so a slow evidence endpoint can never delay a prediction. Failed deliveries back off and retry until the evidence deadline. Local copies go to `agent_events.jsonl` and `agent_receipts.jsonl`. Nothing is sent centrally in offline mode.

**Drift detection.** The newest sessions are compared with the serving model's own last 250 training sessions (returns, volatility, volume), and its forecasts are scored against the baseline once outcomes mature. A signal fires only when a change is both statistically significant (KS test) and larger than limits measured on that model's own history, and must repeat on consecutive events before an episode opens. Details and limits: [DECISIONS.md](DECISIONS.md) section 8.

**Safe mode.** While a drift episode is open the baseline probability is served. The agent does not abstain on clean data, because a missing forecast scores the worst possible Brier loss. The model keeps being scored in the shadow. Abstentions are limited to `INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE` and `DRIFT_UNSAFE`.

**Retraining and promotion gate.** A drift alert queues a retrain, which runs in a background thread once enough labelled rows and enough post-change evidence exist; otherwise it is recorded as `BLOCKED` and retried. A candidate is promoted only if it passes every gate check (minimum rows, training cutoff not after `as_of`, valid probabilities, not worse than the baseline, not worse than the incumbent on unseen rows). A rejected candidate leaves the incumbent serving. The registry swaps the current-model pointer atomically, verifies the model file's SHA-256 on load, and falls back to the previous version if loading fails.

**Frozen thresholds.** Drift and gate rules are constants in `src/nvda/policy.py`; the settings class has no field for them, so environment variables cannot change them.

## Data and DVC

`all_stocks_5yr.csv` (multi-ticker) is filtered to `Name == NVDA` and reduced to `date,open,high,low,close,volume`. The raw file is not committed. Two snapshots are tracked with DVC (`data/nvda.csv.dvc`, remote `dvc-store/` inside the repository, no credentials):

| Snapshot | Git tag | Rows | Range |
|---|---|---|---|
| v1 | `data-v1` | 1,107 | 2013-02-08 to 2017-06-30 |
| v2 | `data-v2` | 1,259 | 2013-02-08 to 2018-02-07 |

Hashes for both are in `evidence/data_manifest.json`. To retrieve the data:

```bash
dvc pull                                                  # current snapshot
git checkout data-v1 -- data/nvda.csv.dvc && dvc checkout data/nvda.csv   # an older snapshot
```


## Testing

```bash
make test        # runs pytest inside the deployment image (Windows: .\tasks.ps1 test)
make test-local  # runs pytest in the local virtualenv

Deployment Link:  https://nvda-21i-0645.onrender.com
```

The default run skips tests marked `slow` (retraining and full lifecycle runs). To run everything:

```bash
python -m pytest -m "slow or not slow"
```

Tests cover data quality, leakage, idempotence, drift, the agent end to end, the API contract, configuration, the mock contract, promotion, the model and tracking (`tests/`). Tests that need `data/nvda.csv` skip when it has not been pulled.

To train a candidate through the gate: `make train` (inside the image) or `make train-local`. Add `--export-manifest evidence/model_manifest.json` to `python -m nvda.cli train` to copy the serving model's manifest into the evidence folder.

## Monitoring

An overlay file adds Prometheus (9090), Alertmanager (9093) and Grafana (3000) to the app. The Slack webhook is read from the environment (or the git-ignored `.env`) at start-up and is never written to a repository file:

```bash
docker compose -f compose.yaml -f compose.monitoring.yaml --profile monitoring up -d
# with the mock as well:
docker compose --env-file .env.mock -f compose.yaml -f compose.monitoring.yaml --profile mock --profile monitoring up -d
```

- Prometheus scrapes `app:8000/metrics` every 5 s and evaluates 7 alert rules (`monitoring/prometheus/alerts.yml`): validation failures, drift detected, submission failures, app down, safe mode held for 5 minutes, failed retrain, no recent events.
- Alertmanager sends firing and resolved alerts to Slack.
- Grafana provisions the Prometheus data source and the 12-panel "NVDA Market Intelligence" dashboard.

A live check against the mock is recorded in `evidence/monitoring_check.json`. A malformed bar fired `NvdaDataValidationFailures`, and Slack received 1 notification with 0 failures. All 14 dashboard queries returned data. Details are in `monitoring/README.md`.

## CI/CD

`.github/workflows/ci.yml` lints and tests on every push, builds the image, and publishes a versioned image to GHCR on `main` and version tags. No registry secrets are stored in the repository.

## Layout

```
src/nvda/      service code (agent, api, client, data, drift, features, gate, lifecycle,
               metrics, model, policy, registry, store, tracking, cli)
tests/         pytest suite
mock/          contract mock of the instructor market API
scripts/       calibrate_drift.py, drive_mock.py, check_submission.py
evidence/      data and model manifests, drift calibration, monitoring check
data/          DVC pointer for the NVDA snapshot
dvc-store/     in-repo DVC remote
monitoring/    see Monitoring
compose.yaml   app, optional mlflow (profile tracking), optional mock (profile mock)
compose.monitoring.yaml   Prometheus, Alertmanager, Grafana (profile monitoring)
.github/       CI: lint, tests, image build, GHCR publish
```

Compose profiles: `tracking` adds an MLflow server (otherwise the app logs to a local SQLite store in the `mlflow` volume); `mock` adds the mock market API. Every container has a memory limit.

## Limitations

- One-day NVDA direction is close to random; the model has not shown predictive skill over the baseline, so the served probability is shrunk toward the baseline. See [DECISIONS.md](DECISIONS.md).
- The drift detector reliably catches strong volatility and volume shocks but only after tens of events, and mostly misses slow return drift; the performance check is the backstop.
- State (decisions, evidence outbox, model registry) lives in SQLite and files on one node and one volume; there is no replication or failover.
- Only price and volume features are used; samples are small (1,259 bars).
- Slack alert delivery needs a webhook supplied at deploy time; it is never stored in the repository.
- Kubernetes (bonus) is not part of this submission yet; the store is single-writer SQLite, so the service must run as one replica.
