# DECISIONS

This document records the design decisions behind the NVDA next-session direction service (roll number 21I-0645). Each decision states what we chose, why, where the evidence is, what we rejected and what remains weak. All decision thresholds are constants in `src/nvda/policy.py`.

The target is P(next close > close) for NVDA. A session is UP only if the next close is strictly higher, so ties are DOWN. The score we optimise is the Brier score.

---

## 1. Data versioning with DVC and a canonical SHA-256

**Decision.** The NVDA slice of the multi-ticker CSV (`Name == NVDA`, six columns `date,open,high,low,close,volume`) is tracked with DVC. We keep two snapshots, each with a git tag:

| Snapshot | Tag | Rows | Range |
|---|---|---|---|
| v1 | `data-v1` | 1,107 | 2013-02-08 to 2017-06-30 |
| v2 | `data-v2` | 1,259 | 2013-02-08 to 2018-02-07 |

The DVC remote is a directory inside the repository (`dvc-store`), so a clone can `dvc pull` without credentials. The 28 MB raw file is never committed. Every prediction carries `data_sha256`, the SHA-256 of a canonical JSON serialisation of the validated bars (`canonical_json`: sorted by date, sorted keys, compact separators, `allow_nan=False`).

**Why.** A model is only reproducible if the exact input can be recovered. The canonical hash is independent of file formatting (line endings, column order, float text), so identical data always yields an identical hash, and any change in a bar changes it. The v1/v2 pair gives us a real "data changed, retrain" scenario.

**Evidence.** `evidence/data_manifest.json` records, per snapshot, the file SHA-256, the DVC md5 and the canonical SHA-256 (v1 `f4404ca2...ffab`, v2 `6037638e...bd8`), with 0 validation failures in both.

**Alternatives rejected.** Committing the CSV to git (bloats history, no data/code separation). A cloud DVC remote (needs credentials, which graders cannot be given). Hashing the raw file only (sensitive to formatting, so it does not identify the data itself).

**Limitation.** The in-repo remote is fine for a 1,259-row file but does not scale to large data.

---

## 2. Validation: drop, never repair; data quality is not drift

**Decision.** `validate_bars` rejects a row when any of these holds, each with its own failure code: bad ISO date, duplicate date (every copy is dropped, since which copy is right is ambiguous), missing field, non-numeric, non-finite, non-positive price, OHLC inconsistent (open/close outside [low, high]), or volume that is negative or not an integer. Rejected rows are reported and counted; they are never repaired, interpolated or replaced. Valid rows are sorted by date.

**Why.** Repairing a bar means inventing a number that then enters features, labels and the data hash. A fabricated bar is worse than a missing one. Malformed input also tells us the feed is faulty, not that the market changed, so it must not trigger retraining. It increments `nvda_data_validation_failures_total` and is reported separately. Drift (section 8) only ever sees bars that passed validation. If the latest bar is invalid, the service abstains with `INVALID_DATA` rather than predict on a bad bar.

**Evidence.** `src/nvda/data.py`; `tests/test_data_quality.py` covers each malformed type.

**Alternatives rejected.** Forward-filling or clipping bad values (silent data fabrication). Treating bad data as drift (would trigger pointless retrains on a feed fault and hide the real cause).

**Limitation.** Dropping a bar leaves a gap, and features that span the gap use the neighbouring sessions. We accept this because the alternative is to guess.

---

## 3. Past-only features and labels

**Decision.** Every feature at row t uses only rows up to t (trailing windows, no centring): lagged log returns (1, 2, 3, 5), two lagged one-day returns, rolling mean and standard deviation of one-day returns over 5/10/20 sessions, range over close, close relative to the 20-day mean, a 20-day volume z-score on log volume, and the open gap. The label at t is 1 if close(t+1) > close(t), else 0, so ties are DOWN. The last row has no next session, so its label is NaN and it is never trained on. `trained_through` is the latest label session actually used, and the training cutoff must not exceed `as_of`.

**Why.** Look-ahead leakage is the most common way a financial model looks good and is not. Trailing windows mean appending or altering later rows cannot change earlier features. Defining the cutoff by the label session (not the feature row) avoids a one-day leak.

**Evidence.** `src/nvda/features.py` (`build_features`, `make_labels`, `training_frame`); `rows_visible_up_to` in `lifecycle.py` and the gate's `cutoff_not_after_as_of` check enforce the cutoff. `tests/test_leakage.py` checks that altering or removing later rows leaves earlier features unchanged, that ties are DOWN, and that the training cutoff never exceeds `as_of`.

**Alternatives rejected.** Centred rolling windows or full-sample scaling (leak the future). Labelling ties as UP (would contradict the README tie rule).

**Limitation.** Features are price and volume only; no news, macro or cross-asset inputs.

---

## 4. Baseline definition and the shrunk blend

**Decision.** The baseline probability is the UP fraction of the last 60 labelled sessions, clipped to [0.05, 0.95] (`BASELINE_WINDOW = 60`, `BASELINE_CLIP`). If there are no labels, it is 0.5. In training, the baseline for row t uses only labels of rows before t, which have already matured. The served probability is `w * model + (1 - w) * baseline`, where w is chosen from the fixed grid (0, 0.25, 0.5, 0.75, 1.0) to minimise the Brier score of the blend on out-of-fold forecasts. The output is clipped to [0, 1] and non-finite values fall back to the baseline.

**Why.** The next-session direction is close to a coin flip, so a flexible model's raw probabilities are overconfident and cost Brier score. Shrinking towards a simple baseline limits that damage, and w = 0 is allowed, which means "serve the baseline" is a legitimate outcome of selection. The clip stops the baseline from ever being extreme.

**Evidence.** `baseline_probability`, `rolling_baseline`, `tune_blend_weight` and `ServingModel` in `src/nvda/model.py`. The manifest of each model stores `oof_baseline` and `oof_blend` metrics next to each other.

**Alternatives rejected.** Serving raw model probabilities (overconfident on a near-random target). A learned stacking layer (more parameters than 1,000 rows can support). A free continuous w (a five-point grid is harder to overfit).

**Limitation.** w is fitted on the same out-of-fold forecasts that are used to report the blend's score, so that score is slightly optimistic. The gate (section 6) re-checks on a separate holdout.

---

## 5. Walk-forward evaluation and Brier-based selection

**Decision.** Candidates are an L2 logistic regression (scaled, `C = 0.05`) and a shallow histogram gradient-boosting classifier (depth 3, 80 iterations, `min_samples_leaf = 40`), compared with the baseline. Evaluation is expanding-window walk-forward with 5 splits, at least 250 training rows and a 1-row gap between train and test. We select by Brier score, and also report log loss, accuracy, balanced accuracy, AUC and coverage (always 1.0, because every row is forecast).

**Why.** Shuffled k-fold would train on the future. Expanding windows with a gap copy how the model is actually used. The lab scores Brier, so Brier is the selection metric. Accuracy alone ignores calibration, and it also rewards a model that is right on the easy days and badly overconfident on the hard ones.

**Evidence.** `walk_forward_folds`, `walk_forward`, `fit_pipeline` in `src/nvda/model.py`; constants `CV_SPLITS`, `CV_MIN_TRAIN_ROWS`, `CV_GAP_ROWS` in `policy.py`. Every run is logged to MLflow with metrics, data hash and gate decision. Selection logic is tested in `tests/test_model.py`, the gate and registry in `tests/test_promotion.py`, and MLflow logging in `tests/test_tracking.py`.

**Measured results (MLflow runs, out-of-fold walk-forward Brier).**

| Data snapshot | Baseline | Logistic | Boosting | Blended (served) | Blend weight | AUC |
|---|---|---|---|---|---|---|
| data-v2 | 0.2512 | 0.2552 | 0.2611 | 0.2497 | 0.25 | 0.489 |
| data-v1 | n/a here | n/a here | n/a here | 0.2500 | 0.5 | n/a here |

These numbers mean there is **no real predictive skill**: both candidates are worse than the baseline on their own, the blend is better by only 0.0015, and an AUC of 0.489 is no better than chance. That is exactly why the served probability is shrunk toward the baseline (section 4) rather than trusted. The blend score is also slightly optimistic, because the weight is fitted on the same out-of-fold forecasts.

**Alternatives rejected.** Random k-fold (leakage). Selecting by accuracy (ignores probability quality). Larger models or deep nets (a few hundred rows of noisy features).

**Limitation.** With 5 pooled folds the out-of-fold sample is about 1,000 rows, and a Brier difference of a few thousandths is within sampling noise. We do not claim a model beats the baseline on that evidence alone.

---

## 6. The promotion gate

**Decision.** A candidate replaces the serving model only if all five checks pass. None is skipped after an earlier failure, so a rejection lists every reason.

1. `min_rows`: at least 250 labelled rows (`GATE_MIN_ROWS`).
2. `cutoff_not_after_as_of`: `trained_through <= as_of`.
3. `probabilities_valid`: all holdout probabilities are finite and within [0, 1].
4. `not_worse_than_baseline`: holdout Brier at most baseline Brier + 0.002 (`GATE_BASELINE_MARGIN`).
5. `not_worse_than_incumbent`: candidate Brier at most 1.02 x the incumbent's (`GATE_INCUMBENT_FACTOR`).

`tests/test_promotion.py` covers the gate and the registry (promotion, rejection, rollback). The holdout is the most recent 120 labelled sessions (`HOLDOUT_ROWS`), and the evaluated model is fitted on rows before it, with a 1-row gap. The model that is actually served is then refitted on all rows.

The incumbent is compared **only on holdout rows it was never fitted on**, that is, rows whose label date is after the incumbent's `trained_through`. If fewer than 30 such rows exist (`GATE_MIN_INCUMBENT_ROWS`), there is no fair comparison, check 5 passes with that reason recorded, and the baseline check decides. If the incumbent's cutoff is unknown we assume it saw everything.

**Why.** An incumbent that was trained through the holdout has seen the answers, so comparing against it in-sample would reject every good candidate (it would look near-perfect). Restricting to unseen rows gives both models the same footing. The baseline check, with only a 0.002 allowance, stops a candidate that is worse than doing nothing clever. A rejected candidate never changes the pointer: the incumbent keeps serving.

**Evidence.** `src/nvda/gate.py`, `src/nvda/lifecycle.py`. Every PROMOTE and REJECT is appended to `models/promotions.jsonl` with the full check list, and an MLflow run records the decision and failed checks. Retrain outcomes are counted in `nvda_model_retrains_total{outcome}`.

**Alternatives rejected.** Promote-if-better on in-sample data. Accuracy as the gate metric. A gate whose margins are tunable at runtime (see section 12).

**Limitation.** A 120-row holdout is small; the 2% and 0.002 margins are judgement values, not statistically derived. The gate protects against a clearly worse model, not against a model that is merely no better.

---

## 7. File registry: atomic pointer, SHA-verified load, fallback

**Decision.** Models live in `models/nvda-vN/{model.joblib, manifest.json}`. `current.json` holds `{version, previous, promoted_at_utc}` and is written to a temporary file and swapped in with `os.replace`. Registering a model is separate from promoting it. On load we recompute the SHA-256 of `model.joblib` and compare it with the manifest; a mismatch, a missing file or an unpickle failure means the model is not loaded. `load_current` then tries the previous version and marks `fell_back`. Version names are never reused, even for rejected candidates.

**Why.** A reader must never see a half-written pointer, and a corrupt artifact must never serve silently. Keeping the previous version gives a one-step rollback with no network. The hash in each manifest ties a prediction (`model_sha256`) to the exact file.

**Evidence.** `src/nvda/registry.py`; `models/promotions.jsonl` is the append-only audit trail.

**Alternatives rejected.** Using the MLflow registry as the source of truth (it would make serving depend on a server that is optional on this machine). Overwriting a single model file (no rollback, torn writes).

**Limitation.** One directory on one node, and `joblib` files must only be loaded from a directory we control. There is no multi-process locking.

---

## 8. Drift

### 8.1 What drift means here

We distinguish two things, and malformed data is neither (section 2).

- **Data drift.** The newest sessions no longer look like the serving model's reference in return level, volatility or traded volume. The reference is the model's own **last 250 training sessions** (`DRIFT_REFERENCE_ROWS`). A longer reference is not useful because NVDA volume trends strongly over the years.
- **Performance drift.** The mean of (model Brier - baseline Brier) over the last 30 matured forecasts exceeds a threshold. This scores the **model**, not what was served, so safe mode (section 9) cannot hide a failing model.

### 8.2 Why significance alone is not enough

A two-sample KS test (`DRIFT_KS_ALPHA = 1e-3`) is sensitive enough that ordinary NVDA noise rejects it. Windows of 30 sessions against 250 reference rows regularly produce tiny p-values for changes that do not matter to a forecaster. Our first design used PSI > 0.25 on 60-session windows, and we replaced it with the test-plus-effect-size rule below. A signal therefore fires only when the change is both significant **and** practically large:

- Standard window, 30 sessions: KS p < 1e-3 **and** effect size at or above its threshold.
- Fast window, 10 sessions: effect size only (too few points for a meaningful KS test), with higher thresholds so only a violent shock passes.
- Effect sizes: return mean is the absolute mean shift in reference standard deviations; volatility is the mean absolute return ratio (fires at the ratio or its inverse); volume is the median volume ratio, and only a surge counts, because a quiet market is not a model risk.

### 8.3 Measured thresholds with a fixed margin and floors

**Decision.** The thresholds are not constants chosen by hand. `calibrate_thresholds` replays the detector's own computation on the model's training history: for start points every 10 sessions, the reference is the 250 sessions before the start and each of the next 120 sessions is compared through both windows. The largest effect seen is "what ordinary markets do". The threshold is 1.25 times that value, never below a floor. If fewer than 20 start points exist, a deliberately conservative fallback is used. The thresholds are stored in the model manifest, so a retrained model brings freshly measured ones.

Floors (standard / fast): return mean 0.4 / 1.2, volatility 1.5 / 3.0, volume 2.0 / 3.0. Performance: threshold = 1.5 x the largest rolling 30-row mean excess in the model's own out-of-fold forecasts, floor 0.01, fallback 0.02.

**Why.** A fixed constant is either too sensitive for a volatile history or blind for a calm one. NVDA's own history is the only honest definition of "ordinary" for this model. The fixed margin and floors keep a short or unusually calm history from producing a hair-trigger.

**Evidence.** Detector and tracker behaviour is tested in `tests/test_drift.py`. `evidence/drift_calibration.json` (real NVDA data, 1,259 rows, `scripts/calibrate_drift.py`). Out-of-time design: each start point is calibrated only on sessions before it. Over 95 start points and 11,022 events, 223 events fired, in 12 of 95 start points, and **all alarmed sessions are 2017-01-04 and 2017-01-05**, the single volume surge in the series. The deployed thresholds (calibrated on all history, 101 starts, 11,436 events) are standard: return mean 0.7146, volatility 2.6077, volume 3.3294; fast: 1.7308, 4.5345, 4.5512. The largest natural effects they derive from are standard 0.5717 / 2.0861 / 2.6635 and fast 1.3847 / 3.6276 / 3.6409.

Detection delay on injected changes (same file, 12 start points each, events until first alarm):

| Injected change | Detected | Median | p90 | Max |
|---|---|---|---|---|
| volatility x2 | 9/12 | 29.0 | 43.0 | 55 |
| volatility x3 | 12/12 | 21.5 | 36.3 | 52 |
| volume x3 | 9/12 | 16.0 | 21.6 | 24 |
| volume x5 | 12/12 | 7.0 | 11.7 | 16 |
| return +0.4%/day | 2/12 | 26.0 | 43.6 | 48 |
| return +1%/day | 6/12 | 33.5 | 42.0 | 46 |

**Honest limits.** Out-of-time, the detector does raise a false alarm, on the 2017-01-04/05 volume surge, which is a genuine event in the data. Strong volatility and volume shocks are caught in all cases at x3 / x5, but with delays of tens of events. Slow return drifts are **mostly missed by data drift** (+0.4%/day detected in only 2 of 12 cases, +1%/day in 6 of 12). For that class the performance check is the backstop, because a drifting mean hurts forecasts even when the return distribution looks normal. We did not measure the performance check's own detection delay on injected drifts in a file we can cite, so we make no numeric claim for it.

### 8.4 Alert life cycle

All counts are in processed events (`DriftTracker`).

- **Confirmation:** a signal must fire on 2 consecutive events (`DRIFT_CONFIRM_EVENTS`) before the state becomes DETECTED. A single noisy day opens nothing.
- **Cooldown:** while an episode stays active, a repeat alert or retry is allowed every 5 events (`DRIFT_COOLDOWN_EVENTS`).
- **Clearing:** 10 consecutive quiet events close the episode (`DRIFT_CLEAR_EVENTS`).
- **Suppression after promotion:** when a new model is promoted, the episode is closed and firing is ignored for 10 events (`DRIFT_SUPPRESS_AFTER_PROMOTE`), because the new model's reference already includes the shifted regime.
- Insufficient samples never open or close an episode.

**Alternatives rejected.** PSI > 0.25 with n >= 30 (our first design; replaced by significance plus measured effect size). Fixed constant thresholds (see above). Alerting on the first firing event (flapping).

---

## 9. Safe mode and the retrain guard

**Decision.** While a drift episode is open, the served probability is the baseline. The service does **not** abstain on clean data, because a missing or abstained forecast scores a Brier loss of 1, the worst possible, while the baseline scores the baseline Brier. The model keeps being scored in the shadow (`forecasts.model_p`), so performance drift remains measurable. The model returns only after a retrained candidate passes the gate, or the episode closes on its own. Abstention is limited to `INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE` and `DRIFT_UNSAFE`, and `DRIFT_UNSAFE` is used only if serving even the baseline is truly unsafe. When no model is loaded, the baseline is served and the fallback is logged.

**Why.** Under a sustained trend, a model trained before the shift is wrong in a systematic way, and the baseline (a recent UP fraction) adapts within weeks. In development experiments on one simulated sustained trend, a stale model scored roughly 0.02 Brier worse than the baseline. This is an observation from a single experiment, not a committed measurement, and should be read as such.

**Retrain guard.** A drift alert only queues a retrain request. The retrain runs when there are at least 250 labelled rows **and** at least 10 matured forecasts observed on or after the estimated change point (`RETRAIN_MIN_POST_CHANGE`). Otherwise it is recorded as `BLOCKED` and retried on later events, so we never fit a "new regime" model on a handful of post-shift rows. Training runs in a background thread, so polling and prediction never stop. A failed or rejected retrain leaves the baseline in place and is counted in `nvda_model_retrains_total{outcome}` (`promoted`, `rejected`, `failed`).

**Evidence.** `agent.py` (`_predict_payload`, `_maybe_retrain`, `_retrain_worker`); `drift.check_performance`; `nvda_model_retrains_total`. End-to-end behaviour (safe mode, blocked and promoted retrains, rejection) is exercised in `tests/test_agent_e2e.py`; the HTTP surface and metric names in `tests/test_api_contract.py`; the market contract the agent talks to in `tests/test_mock_contract.py`.

**Alternatives rejected.** Abstaining on drift (guaranteed worst score on clean events). Retraining immediately on the first alert (too few post-change rows to fit or to gate). Blocking the polling loop during training.

**Limitation.** In safe mode the service forgoes any real model skill; given that the model shows no demonstrated skill over the baseline (see Known limitations), we accept that cost.

---

## 10. Idempotent submission

**Decision.**

1. **Persist before send.** The full prediction envelope is written to the SQLite `decisions` table with status `PENDING` before any HTTP call. Once a row exists for `(session_id, event_id)` it is never replaced: **the first payload wins**.
2. **Identical resend.** Any retry, or a retry after restart, sends the stored bytes. Only a receipt moves a row to `ACCEPTED`, and an accepted event is never re-decided.
3. **Retry policy.** Only 429, 503 and network errors are retried, with the same body, honouring `Retry-After` (capped at 30 s) and otherwise exponential backoff (0.5 s base, 8 s cap, at most 8 attempts). The client never sleeps past `deadline_utc`, and it learns the server clock from `Date` headers because server time is authoritative.
4. **No retry** on 401, 403, 409, 422 or any other final status: these will not change on resend, and a repeated 409 or 422 would only add noise. The result and reason are recorded.
5. **No `MISSED`** is ever sent; it is not in the status values we produce.
6. Every attempt is written to `predictions.jsonl` (one line per attempt, including failures). The bearer token is only placed in the request header and is scrubbed from any error text.

**Why.** If the process dies between deciding and receiving a receipt, re-deciding could produce a different probability and a 409 conflict, or silently score a different forecast than the one logged. Persisting first makes the decision a durable fact.

**Evidence.** `src/nvda/store.py` (`save_pending`, `mark_accepted`), `src/nvda/client.py`; `tests/test_idempotence.py` covers persist-before-send and identical resend.

**Alternatives rejected.** Recomputing the prediction on retry (not idempotent). Retrying every failure (can resend an invalid payload for the whole deadline). An in-memory cache (lost on restart).

**Limitation.** SQLite on one node; a lost volume means lost decisions (section Known limitations).

---

## 11. Evidence outbox, separate from prediction

**Decision.** Operational evidence for `/v1/agent-events` (a DRIFT_CHECK on every processed event, plus validation, retrain, quality, promote and reject records) is written to a SQLite outbox and sent by a separate worker thread, every 2 seconds. Failures back off (up to 60 s) and are retried until `evidence_deadline_utc`; a final-status error or a passed deadline marks the item dead. Local logs (`agent_events.jsonl`, `agent_receipts.jsonl`) are written regardless.

**Why.** A slow or failing evidence endpoint must never delay a prediction that has a deadline. The outbox also lets evidence be delivered after an event closes, which the contract allows.

**Evidence.** `Agent.flush_evidence`, `_evidence_loop` and `Store.enqueue_evidence`/`due_evidence`; the metric `evidence_pending` shows the queue size.

**Alternatives rejected.** Sending evidence inline in the prediction path (couples the two deadlines). Dropping evidence on first failure.

**Limitation.** Evidence is at-least-once from our side; the endpoint is expected to treat identical resends as idempotent.

---

## 12. Frozen thresholds in code

**Decision.** Every drift and quality-gate rule is a constant in `src/nvda/policy.py`. The `Settings` class has no field for any of them, and `extra="ignore"` means setting an environment variable with such a name has no effect. Offline mode needs no credentials; replay mode refuses to start unless `MARKET_API_URL`, `MARKET_API_TOKEN` and `SESSION_ID` are set.

**Why.** If an environment variable could loosen the gate or the drift rule, a run could be made to pass by configuration instead of by behaviour, and the graded behaviour would not be reproducible from the code.

**Evidence.** `src/nvda/policy.py`, `src/nvda/config.py`; `tests/test_config.py` covers the mode rules and that threshold-named environment variables have no effect.

**Honest note.** What is frozen is the **structure and the procedure**: the margin (1.25), the floors, the windows, the confirmation counts. The drift magnitudes themselves are computed by that frozen procedure from the model's own history and stored in the manifest, so they differ per model and are not literally written in `policy.py`. They change only when a model is retrained, never through configuration, and they are exported with every model manifest and in `evidence/drift_calibration.json`.

**Alternatives rejected.** Environment-tunable thresholds (breaks reproducibility). Hard-coding numeric drift magnitudes (see 8.3).

**Limitation.** Changing a rule needs a code change, a review and a redeploy, by design.

---

## 13. Operations on a small laptop

**Decision.** The machine has 7.7 GB of RAM and Docker is capped at 3 GB, so every container has a memory limit: the app 768 MB, the optional MLflow server 640 MB, the optional mock market 128 MB, Prometheus 256 MB, Grafana 256 MB and Alertmanager 64 MB. Running the app, the mock and all monitoring together used about 410 MB measured. Only one stack runs at a time. The MLflow server is an optional Compose profile (`tracking`), and by default the app logs to a local SQLite store in a volume (`sqlite:////mlflow/mlflow.db`), which saves 640 MB. The contract mock is behind the `mock` profile. Kubernetes is a bonus, deferred for now; it would run only after Compose is down.

**Why.** Docker's engine stopped under memory pressure during development, and a mistyped Dockerfile instruction also cost a build. Hard limits make failure local to one container instead of the whole VM.

**Evidence.** `compose.yaml` (`mem_limit` entries, `profiles`, the `MLFLOW_TRACKING_URI` default of a local SQLite store in the `mlflow` volume). State lives in named volumes (`evidence`, `models`, `mlflow`), so `docker compose down` keeps it. The container runs as an unprivileged user and has a health check on `/health`. The default run of the test suite skips the heavy retraining scenarios (`slow` marker), so `make test` is practical on this machine; `pytest -m "slow or not slow"` runs everything.

**Alternatives rejected.** Running monitoring, MLflow and the app together without profiles. A heavy orchestrator such as Airflow (not needed for this loop).

**Limitation.** Single node, no horizontal scaling in the Compose deployment.

---

## 14. Monitoring and alerting

**Decision.** Prometheus scrapes the app every 5 s. The alerts fire on events that need a person's attention:
- data validation failures and submission failures, as an increase over 5 minutes;
- drift held for 30 s, and safe mode held for 5 minutes;
- the app being down for 1 minute;
- a failed retrain;
- no new events for 10 minutes.

Alertmanager posts to Slack. The webhook is read from the environment at container start-up, written to a mode-600 file inside the container, and referenced through `api_url_file`. It never appears in a repository file. Grafana's start-up network calls (plugin pre-install and update checks) are switched off. On this connection they timed out, and Grafana did not open its HTTP port for several minutes.

**Why.** Each alert maps to a decision the agent cannot make for itself. Validation and submission failures are the most urgent, because they cost score directly. Drift and safe mode are informational, because the agent already handles them. The webhook stays out of git because it is a credential.

**Evidence.** `evidence/monitoring_check.json`:
- The target was up and all 7 rules were healthy.
- A malformed bar fired `NvdaDataValidationFailures`.
- Slack got 1 notification with 0 failures.
- All 14 dashboard queries returned data.

**Alternatives rejected.** Putting the webhook in `alertmanager.yml`, because it is a secret. Alerting on every drift check, because it is too noisy: the agent already confirms drift across two events.

## Known limitations

- **No real predictive skill on this data.** One-day NVDA direction is close to random. The pipeline is built to avoid claiming otherwise: the baseline is a candidate in every comparison, w = 0 is selectable, and the gate only rejects a clearly worse model. A model that merely ties the baseline is expected, and a test (`test_pipeline_does_not_invent_skill_on_noise`) checks that the pipeline does not invent skill on noise. The measured Brier figures are in section 5; they confirm the model does not beat the baseline.
- **Drift detector sensitivity.** Out-of-time, the only alarm on the real series is the 2017-01-04/05 volume surge. Slow return drifts (+0.4%/day detected in 2 of 12 cases, +1%/day in 6 of 12) are mostly missed by the data check, and detection delays for injected shocks are tens of events. The performance check is the backstop and its own delay is not measured in a committed file.
- **Safe-mode claim.** The observation that a stale model under a sustained trend is worse than the baseline (about +0.02 Brier in one simulated trend) comes from a development experiment and is not backed by a committed file.
- **Small samples.** A 120-row holdout, about 1,000 out-of-fold rows and 1,259 bars total mean that small Brier differences are within noise; the gate margins are judgement values.
- **SQLite and files, single node.** The decision store, the evidence outbox and the model registry are local to one machine and one volume. There is no replication, no multi-process locking and no failover.
- **Alert delivery.** Real Slack delivery depends on a webhook that is supplied at deploy time and is never stored in the repository.
