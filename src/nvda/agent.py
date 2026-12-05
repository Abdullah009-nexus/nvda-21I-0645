"""The listener agent: poll, validate, check drift, predict, submit, and retrain on drift.

One ``tick()`` handles one poll of the session. Everything that matters for correctness is
persisted before it is acted on (see ``store.py``), so a restart can neither change an accepted
decision nor lose evidence.

Safe mode: while a drift episode is open the served probability is the baseline, never an
abstention. The model keeps being scored in the shadow, and returns only after a retrained
candidate passes the quality gate (or the episode closes on its own).
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from nvda import data, drift, features, lifecycle, policy
from nvda.client import GAVE_UP_FINAL_STATUS, MarketClient, parse_utc
from nvda.config import Settings
from nvda.metrics import Metrics
from nvda.model import FitReport, baseline_probability, fit_pipeline
from nvda.registry import Registry
from nvda.store import ACCEPTED, PENDING, Store, dumps_payload, utc_now

# agent states reported on /agent/status
S_STARTING, S_OFFLINE, S_WAITING, S_IDLE = "STARTING", "OFFLINE", "WAITING", "IDLE"
S_PROCESSING, S_FINISHED, S_ERROR = "PROCESSING", "FINISHED", "ERROR"

FINISHED_POLL_SECONDS = 30.0
BASELINE_VERSION = "nvda-baseline"
BASELINE_SHA256 = hashlib.sha256(b"nvda-baseline-v1").hexdigest()
MAX_EVIDENCE_BYTES = 60_000  # the endpoint accepts 64 KiB; keep a margin


def _json_safe(value: Any) -> Any:
    def convert(obj: Any) -> Any:
        if hasattr(obj, "item"):
            return obj.item()
        return str(obj)
    return json.loads(json.dumps(value, default=convert, allow_nan=False))


class Agent:
    def __init__(self, settings: Settings, *, store: Store, registry: Registry,
                 client: MarketClient | None = None, metrics: Metrics | None = None,
                 retrain_sync: bool = False,
                 fit_fn: Callable[..., FitReport] = fit_pipeline) -> None:
        self.settings = settings
        self.store = store
        self.registry = registry
        self.client = client
        self.metrics = metrics or Metrics()
        self.fit_fn = fit_fn
        self.retrain_sync = retrain_sync
        self.session_id = settings.session_id or "offline"

        self.state = S_OFFLINE if not settings.is_replay else S_STARTING
        self.last_action: str | None = None
        self.last_event_id: str | None = None
        self.last_receipt_id: str | None = None
        self.loaded = None
        self.reference: dict[str, Any] | None = None
        self.tracker = drift.DriftTracker()
        self.pending_retrain = False
        self.change_as_of: str | None = None
        self._streak_start: str | None = None
        self._cooldown = 0
        self._blocked_count = 0
        self._trigger_evidence_id: str | None = None
        self._retrain_thread: threading.Thread | None = None
        # the worker thread hands its result to the tick thread through a queue (no lost update)
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._warmed = False
        self._evidence_deadline: datetime | None = None
        self.finished = False
        self._last_error_sig: str | None = None
        self._state_path = Path(store.root) / "agent_state.json"
        self._load_state()
        self._restore_last_decision()

    # ---- episode state survives a restart ---------------------------------------------
    def _save_state(self) -> None:
        state = {"tracker": asdict(self.tracker), "pending_retrain": self.pending_retrain,
                 "change_as_of": self.change_as_of, "streak_start": self._streak_start,
                 "cooldown": self._cooldown, "finished": self.finished}
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def _restore_last_decision(self) -> None:
        """After a restart /agent/status must still show the last event and receipt."""
        row = self.store.latest_decision(self.session_id)
        if row is None:
            return
        self.last_event_id = row["payload"].get("event_id")
        if row.get("receipt"):
            self.last_receipt_id = row["receipt"].get("receipt_id")
        for entry in reversed(self.store.recent_actions(1)):
            self.last_action = entry
        if self.settings.is_replay:
            self.state = S_STARTING

    def _load_state(self) -> None:
        try:
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
            self.tracker = drift.DriftTracker(**state["tracker"])
            self.pending_retrain = bool(state["pending_retrain"])
            self.change_as_of = state["change_as_of"]
            self._streak_start = state["streak_start"]
            self._cooldown = int(state["cooldown"])
            self.finished = bool(state.get("finished", False))
        except (OSError, ValueError, KeyError, TypeError):
            return  # first start, or an unreadable file: begin with a clean slate

    # ---- helpers ---------------------------------------------------------------------
    @property
    def safe_mode(self) -> bool:
        return self.tracker.active

    @property
    def ready(self) -> bool:
        return self.loaded is not None

    @property
    def model_version(self) -> str | None:
        return self.loaded.version if self.loaded else None

    def status(self) -> dict[str, Any]:
        return {"roll_no": self.settings.roll_no, "last_event_id": self.last_event_id,
                "state": self.state, "last_action": self.last_action,
                "model_version": self.model_version, "drift_detected": self.tracker.active,
                "last_receipt_id": self.last_receipt_id, "safe_mode": self.safe_mode}

    def latest_prediction(self) -> dict[str, Any] | None:
        row = self.store.latest_decision(self.session_id)
        return row["payload"] if row else None

    def emit(self, action: str, outcome: str, *, event_id: str | None,
             details: dict[str, Any] | None = None) -> str:
        """Write the local trace and queue the central evidence. Returns the evidence id."""
        details = _json_safe(details or {})
        self.last_action = action
        self.store.log_event(roll_no=self.settings.roll_no, session_id=self.session_id,
                             event_id=event_id, action=action, outcome=outcome,
                             model_version=self.model_version, details=details)  # full detail
        if len(json.dumps(details)) > MAX_EVIDENCE_BYTES:  # only the central copy is capped
            details = {"truncated": True, "keys": sorted(details)}
        evidence_id = f"{(event_id or 'session')[:60]}-{action.lower()}-{uuid.uuid4().hex[:8]}"
        if self.settings.is_replay:
            self.store.enqueue_evidence(self.session_id, evidence_id, {
                "schema_version": "1.0", "roll_no": self.settings.roll_no,
                "session_id": self.session_id, "event_id": event_id,
                "evidence_id": evidence_id, "timestamp_utc": utc_now(), "action": action,
                "outcome": outcome, "model_version": self.model_version, "details": details})
        return evidence_id

    # ---- start-up --------------------------------------------------------------------
    def bootstrap(self) -> None:
        """Load the serving model, training one from the development CSV if none exists."""
        self._reload_model()
        if self.loaded is None:
            self._train_from_dataset()
            self._reload_model()
        if not self.settings.is_replay:
            self.state = S_OFFLINE
        elif self.state == S_STARTING:
            self.state = S_WAITING

    def safe_bootstrap(self) -> None:
        """Bootstrap for a background thread: a failure is recorded, never silent."""
        try:
            self.bootstrap()
        except Exception as exc:
            self.state = S_ERROR
            self.emit("ERROR", "BOOTSTRAP_FAILED", event_id=None,
                      details={"error": f"{type(exc).__name__}: {exc}"})

    def _reload_model(self) -> None:
        self.loaded = self.registry.load_current()
        self.reference = None
        if self.loaded is not None:
            self.reference = self.loaded.manifest.get("drift_reference")
        self.metrics.set_model(self.model_version)

    def _train_from_dataset(self) -> None:
        path = Path(self.settings.dataset_path)
        if not path.exists():
            return
        result = data.validate_bars(data.load_bars_csv(path))
        if not result.ok:
            return
        train = features.training_frame(data.frame_from_bars(result.clean))
        info = {"tag": "development-csv", "rows": len(result.clean),
                "last_date": result.clean[-1]["date"], "file_sha256": data.sha256_file(path),
                "canonical_sha256": data.canonical_sha256(result.clean)}
        lifecycle.run_training(
            train, registry=self.registry, data_info=info, as_of=result.clean[-1]["date"],
            tracking_uri=self.settings.mlflow_tracking_uri, trigger="startup",
            fit_fn=self.fit_fn, bars=result.clean)

    # ---- polling ---------------------------------------------------------------------
    def tick(self) -> float:
        """One poll. Returns the number of seconds to wait before the next one."""
        self._apply_retrain_result()
        if not self.settings.is_replay or self.client is None:
            return self.settings.poll_seconds
        if self.finished:  # the session is over: no more prediction polling
            return FINISHED_POLL_SECONDS
        res = self.client.get_session()
        if not res.ok or not res.body:
            self.state = S_ERROR
            self._error_once("SESSION_UNAVAILABLE", None,
                             {"status": res.status, "error": res.error})
            return self.settings.poll_seconds
        self._last_error_sig = None
        sess = res.body
        if sess.get("evidence_deadline_utc"):
            self._evidence_deadline = parse_utc(sess["evidence_deadline_utc"])
        phase = sess.get("phase")
        wait = float(sess.get("poll_seconds") or self.settings.poll_seconds)
        if phase == "WAITING":
            self._warm_up()
            self.state = S_WAITING
        elif phase in ("OPEN", "CLOSED"):
            self._on_event_phase(sess, phase)
        elif phase == "FINISHED":
            self._on_finished(sess)
        return wait

    def _error_once(self, outcome: str, event_id: str | None, details: dict[str, Any]) -> None:
        """Record a repeating failure once, not on every poll (a long outage stays quiet)."""
        signature = f"{outcome}:{details.get('status')}"
        if signature == self._last_error_sig:
            return
        self._last_error_sig = signature
        self.emit("ERROR", outcome, event_id=event_id, details=details)

    def _warm_up(self) -> None:
        if self._warmed:
            return
        res = self.client.get_bars(self.settings.bars_limit)
        if res.ok and res.body:
            result = data.validate_bars(res.body.get("bars") or [])
            self.store.merge_bars(result.clean)
            self.metrics.validation_failures.inc(len(result.failures))
            self._warmed = True
            self.emit("FETCH", "WARMUP", event_id=None,
                      details={"rows": len(result.clean), "failures": len(result.failures)})

    def _on_event_phase(self, sess: dict[str, Any], phase: str) -> None:
        event_id = sess.get("event_id")
        if not event_id:
            return
        row = self.store.get_decision(self.session_id, event_id)
        if row is not None:
            if row["status"] == PENDING:
                self._submit(sess, row)  # identical resend recovers a lost receipt
            self.state = S_IDLE
            return
        if phase == "OPEN":
            self.state = S_PROCESSING
            self.process_event(sess)
            if self.state == S_PROCESSING:
                self.state = S_IDLE

    def _on_finished(self, sess: dict[str, Any]) -> None:
        if not self.finished:
            res = self.client.get_bars(self.settings.bars_limit)
            if res.ok and res.body:
                result = data.validate_bars(res.body.get("bars") or [])
                self.store.merge_bars(result.clean)
                self._settle()
                self.emit("FETCH", "FINISHED", event_id=None,
                          details={"final_as_of": sess.get("as_of")})
                self.finished = True  # only once the final bar is in and outcomes are settled
                self._save_state()
            else:
                self._error_once("FINAL_BARS_UNAVAILABLE", None,
                                 {"status": res.status, "error": res.error})
        self.state = S_FINISHED

    # ---- one event -------------------------------------------------------------------
    def process_event(self, sess: dict[str, Any]) -> None:
        started = time.perf_counter()
        event_id, as_of = sess["event_id"], sess["as_of"]
        res = self.client.get_bars(self.settings.bars_limit)
        if not res.ok or not res.body:
            self.emit("ERROR", "BARS_UNAVAILABLE", event_id=event_id,
                      details={"status": res.status, "error": res.error})
            return
        body = res.body
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (
                sess.get("session_id", self.session_id), event_id, as_of):
            self.emit("FETCH", "MISMATCH", event_id=event_id,
                      details={"expected": [event_id, as_of],
                               "got": [body.get("event_id"), body.get("as_of")]})
            return  # event changed between requests: discard and re-poll
        raw = body.get("bars") or []
        self.emit("FETCH", "OK", event_id=event_id, details={"rows": len(raw), "as_of": as_of})
        self._guarded("ARCHIVE", event_id, lambda: self._archive_snapshot(event_id, raw))

        result = data.validate_bars(raw)
        if result.failures:
            self.metrics.validation_failures.inc(len(result.failures))
        self.emit("VALIDATE", "FAILURES" if result.failures else "OK", event_id=event_id,
                  details={"failures": [self._failure(f) for f in result.failures][:50],
                           "clean_rows": len(result.clean)})
        self.store.merge_bars(result.clean)
        history = self.store.history()
        latest_valid = bool(result.clean) and result.clean[-1]["date"] == as_of \
            and bool(history) and history[-1]["date"] == as_of

        # Drift and retraining must never stop a decision: each step is isolated, so a failure
        # in one is recorded as evidence and the prediction still goes out.
        self._guarded("SETTLE", event_id, self._settle)
        checked = self._guarded("DRIFT_CHECK", event_id,
                                lambda: self._check_drift(event_id, history))
        if checked is not None:
            reading, _, out = checked
            self._guarded("RETRAIN", event_id,
                          lambda: self._maybe_retrain(event_id, as_of, history, reading, out))

        data_sha = self._data_sha(raw)
        if not latest_valid or data_sha is None:
            payload = self._abstain_payload(sess, raw, "INVALID_DATA")
            self.emit("ABSTAIN", "INVALID_DATA", event_id=event_id,
                      details={"reason": "latest bar missing or failed validation"
                               if latest_valid is False else "snapshot could not be hashed",
                               "as_of": as_of})
        elif len(history) < 2:
            payload = self._abstain_payload(sess, raw, "INSUFFICIENT_DATA")
            self.emit("ABSTAIN", "INSUFFICIENT_DATA", event_id=event_id, details={"rows": 1})
        else:
            try:
                payload = self._predict_payload(sess, raw, history, event_id)
            except Exception as exc:  # no forecast could be built: say so instead of going silent
                self.emit("ERROR", "PREDICT_FAILED", event_id=event_id,
                          details={"error": f"{type(exc).__name__}: {exc}"})
                payload = self._abstain_payload(sess, raw, "MODEL_UNAVAILABLE")
        row = self.store.save_pending(self.session_id, event_id, payload)
        self.metrics.latency.observe(time.perf_counter() - started)
        self.metrics.last_event.set(time.time())
        self.last_event_id = event_id
        self._guarded("STATE", event_id, self._save_state)
        self._submit(sess, row)

    def _guarded(self, step: str, event_id: str | None, fn: Callable[[], Any]) -> Any:
        """Run one non-essential step; on failure record it and carry on."""
        try:
            return fn()
        except Exception as exc:
            try:
                self.emit("ERROR", f"{step}_FAILED", event_id=event_id,
                          details={"error": f"{type(exc).__name__}: {exc}"})
            except Exception:  # even logging failed (disk): nothing more to do here
                pass
            return None
    @staticmethod
    def _failure(failure: Any) -> dict[str, Any]:
        return failure if isinstance(failure, dict) else {"detail": str(failure)}

    def _archive_snapshot(self, event_id: str, raw: list[dict[str, Any]]) -> None:
        folder = Path(self.settings.evidence_path) / "snapshots"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{event_id}.json").write_text(
            json.dumps(raw, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    def _data_sha(self, raw: list[dict[str, Any]]) -> str | None:
        try:
            return data.canonical_sha256(sorted(
                raw, key=lambda b: str(b.get("date")) if isinstance(b, dict) else ""))
        except Exception:  # malformed rows (missing keys, odd types): no hash, not a crash
            return None

    def _envelope(self, sess: dict[str, Any], raw: list[dict[str, Any]]) -> dict[str, Any]:
        m = self.loaded.manifest if self.loaded else {}
        if m and (m.get("trained_through") or "9999") > sess["as_of"]:
            m = {}  # a model trained past this event is unusable here: do not claim it
        return {
            "schema_version": "1.0", "roll_no": self.settings.roll_no,
            "session_id": sess.get("session_id", self.session_id),
            "event_id": sess["event_id"], "symbol": sess.get("symbol", "NVDA"),
            "as_of": sess["as_of"], "target_date": sess.get("next_session"),
            "model_version": self.model_version if m else None,
            "model_sha256": m.get("model_sha256"),
            "trained_through": m.get("trained_through"), "data_sha256": self._data_sha(raw),
            "drift_detected": bool(self.tracker.active)}

    def _abstain_payload(self, sess: dict[str, Any], raw: list[dict[str, Any]],
                         reason: str) -> dict[str, Any]:
        payload = self._envelope(sess, raw)
        payload.update(status="ABSTAINED", direction=None, probability_up=None,
                       reason_code=reason)
        return payload

    def _predict_payload(self, sess: dict[str, Any], raw: list[dict[str, Any]],
                         history: list[dict[str, Any]], event_id: str) -> dict[str, Any]:
        as_of = sess["as_of"]
        frame = data.frame_from_bars(history)
        labels = features.make_labels(frame)
        baseline_p = baseline_probability(labels.dropna().to_numpy())
        usable = (self.loaded is not None
                  and (self.loaded.manifest.get("trained_through") or "9999") <= as_of)
        feats = features.latest_features(frame) if usable else None
        model_p = None
        if usable and feats is not None:
            model_p = float(self.loaded.model.predict_up(feats, baseline_p))

        served = baseline_p if (self.safe_mode or model_p is None) else model_p
        payload = self._envelope(sess, raw)
        if not usable or model_p is None:
            # no usable model: serve the baseline, never abstain on clean data
            payload.update(model_version=BASELINE_VERSION, model_sha256=BASELINE_SHA256,
                           trained_through=as_of)
        payload.update(status="PREDICTED", probability_up=served,
                       direction="UP" if served > 0.5 else "DOWN", reason_code="OK")
        if sess.get("next_session"):  # without a target date the outcome cannot be settled
            self.store.record_forecast(
                session_id=self.session_id, event_id=event_id, as_of=as_of,
                target_date=sess["next_session"], probability_up=served,
                baseline_p=baseline_p, model_version=payload["model_version"], model_p=model_p)
        self.emit("PREDICT", "BASELINE_SAFE_MODE" if self.safe_mode else "OK",
                  event_id=event_id,
                  details={"probability_up": served, "baseline_p": baseline_p,
                           "model_p": model_p, "safe_mode": self.safe_mode,
                           "model_usable": bool(usable)})
        return payload

    # ---- submission ------------------------------------------------------------------
    def _submit(self, sess: dict[str, Any], row: dict[str, Any]) -> None:
        event_id = row["payload"]["event_id"]
        deadline = parse_utc(sess["deadline_utc"]) if sess.get("deadline_utc") else None

        def on_attempt(attempt: int, status: int | None, body: dict[str, Any] | None,
                       error: str | None) -> None:
            n = self.store.next_attempt(self.session_id, event_id)
            self.store.log_attempt(
                roll_no=self.settings.roll_no, session_id=self.session_id, event_id=event_id,
                attempt_no=n, payload=row["payload"], http_status=status,
                receipt=body if status in (200, 201) else None, error=error)

        result = self.client.post_prediction(row["payload_json"], deadline=deadline,
                                             on_attempt=on_attempt)
        if result.ok and result.body and result.body.get("receipt_id"):
            self.store.mark_accepted(self.session_id, event_id, result.body)
            self.last_receipt_id = result.body["receipt_id"]
            self.metrics.predictions.labels(row["payload"]["status"]).inc()
            self.emit("SUBMIT", "ACCEPTED", event_id=event_id,
                      details={"receipt_id": self.last_receipt_id, "http_status": result.status,
                               "attempts": result.attempts})
            return
        self.metrics.submission_failures.inc()
        refused = (result.gave_up == GAVE_UP_FINAL_STATUS and result.status is not None
                   and 400 <= result.status < 500)
        if refused:  # 401/403/409/422 are final; any other status stays pending and is resent
            self.store.mark_failed(self.session_id, event_id)
        self.emit("ERROR", "SUBMIT_FAILED", event_id=event_id,
                  details={"status": result.status, "error": result.error,
                           "gave_up": result.gave_up, "attempts": result.attempts})

    # ---- drift -----------------------------------------------------------------------
    def _settle(self) -> None:
        closes = {b["date"]: b["close"] for b in self.store.history()}
        self.store.settle_forecasts(self.session_id, closes)

    def _reference(self, history: list[dict[str, Any]]) -> dict[str, Any] | None:
        if self.reference is None and self.loaded is not None:
            through = self.loaded.manifest.get("trained_through")
            self.reference = drift.build_reference(history, through=through)
        return self.reference

    def _check_drift(self, event_id: str, history: list[dict[str, Any]]):
        reference = self._reference(history)
        reading = drift.check_data_drift(reference, history)
        matured = self.store.matured_forecasts(self.session_id, policy.DRIFT_PERF_WINDOW * 2)
        perf = drift.check_performance(
            matured, (reference or {}).get("perf_threshold"))
        fired = reading.fired or perf.fired
        as_of = history[-1]["date"] if history else None
        if fired and self._streak_start is None:
            self._streak_start = as_of
        elif not fired and not self.tracker.active:
            self._streak_start = None
        out = self.tracker.update(fired, insufficient=reading.insufficient and perf.insufficient)
        if out.opened:
            self.change_as_of = self._streak_start
        if out.cleared:  # the episode ended on its own: forget its change point and request
            self._streak_start = self.change_as_of = None
            self.pending_retrain = False

        m = self.metrics
        m.drift_detected.set(1 if self.tracker.active else 0)
        m.safe_mode.set(1 if self.safe_mode else 0)
        for c in reading.checks:
            if c.tier == "standard":
                m.drift_effect.labels(c.series).set(c.effect)
                if c.pvalue is not None:
                    m.drift_pvalue.labels(c.series).set(c.pvalue)
        if perf.brier_excess is not None:
            m.brier_excess.set(perf.brier_excess)
        outcome = ("DETECTED" if self.tracker.active else
                   "SUPPRESSED" if out.suppressed else
                   "INSUFFICIENT_SAMPLE" if reading.insufficient else "OK")
        self._trigger_evidence_id = self.emit(
            "DRIFT_CHECK", outcome, event_id=event_id,
            details={"data": reading.as_dict(), "performance": perf.as_dict(),
                     "episode_open": self.tracker.active, "opened": out.opened,
                     "cleared": out.cleared, "reference_through":
                         (reference or {}).get("through"),
                     "calibration": (reference or {}).get("calibration"),
                     "criteria": {"ks_alpha": policy.DRIFT_KS_ALPHA,
                                  "confirm_events": policy.DRIFT_CONFIRM_EVENTS}})
        return reading, perf, out

    # ---- retraining ------------------------------------------------------------------
    def _maybe_retrain(self, event_id: str, as_of: str, history: list[dict[str, Any]],
                       reading: drift.DataReading, out: drift.TrackerOutput) -> None:
        if self._cooldown > 0:
            self._cooldown -= 1
        if out.actionable:
            self.pending_retrain = True
        if not self.tracker.active:  # no open episode, no retraining (also stops repeat retries)
            self.pending_retrain = False
        if not self.pending_retrain or self._retrain_thread is not None or self._cooldown > 0:
            return
        reasons = reading.reasons or ["performance"]
        labelled = len(features.training_frame(data.frame_from_bars(history)))
        change = self.change_as_of or as_of
        matured_after = sum(1 for m in self.store.matured_forecasts(self.session_id, 1000)
                            if m["as_of"] >= change)
        blocked = []
        if labelled < policy.GATE_MIN_ROWS:
            blocked.append(f"labelled rows {labelled} < {policy.GATE_MIN_ROWS}")
        if matured_after < policy.RETRAIN_MIN_POST_CHANGE:
            blocked.append(f"matured forecasts after change {matured_after} < "
                           f"{policy.RETRAIN_MIN_POST_CHANGE}")
        details = {"trigger_evidence_id": self._trigger_evidence_id, "reasons": reasons,
                   "change_as_of": change, "labelled_rows": labelled,
                   "matured_after_change": matured_after, "data_rows": len(history)}
        if blocked:
            if self._blocked_count % policy.DRIFT_COOLDOWN_EVENTS == 0:
                self.emit("RETRAIN_REQUESTED", "BLOCKED", event_id=event_id,
                          details={**details, "blocked_by": blocked})
            self._blocked_count += 1
            self.metrics.retrain_blocked.inc()
            return
        self._blocked_count = 0
        self.emit("RETRAIN_REQUESTED", "STARTED", event_id=event_id, details=details)
        info = {"tag": f"{self.session_id}-{as_of}", "rows": len(history), "last_date": as_of,
                "canonical_sha256": data.canonical_sha256(history), "source": "agent-store"}
        context = {"event_id": event_id, "as_of": as_of, "data": info,
                   "old_version": self.model_version}
        if self.retrain_sync:
            self._retrain_worker(history, as_of, info, context)
            self._apply_retrain_result()
        else:
            self._retrain_thread = threading.Thread(
                target=self._retrain_worker, args=(history, as_of, info, context), daemon=True)
            self._retrain_thread.start()

    def _retrain_worker(self, history: list[dict[str, Any]], as_of: str, info: dict[str, Any],
                        context: dict[str, Any]) -> None:
        try:
            train = lifecycle.rows_visible_up_to(
                features.training_frame(data.frame_from_bars(history)), as_of)
            outcome = lifecycle.run_training(
                train, registry=self.registry, data_info=info, as_of=as_of,
                tracking_uri=self.settings.mlflow_tracking_uri, trigger="drift",
                fit_fn=self.fit_fn, bars=history)
            self._results.put(("done", outcome, context))
        except Exception as exc:  # a failed retrain must never stop the listener
            self._results.put(("error", exc, context))

    def _apply_retrain_result(self) -> None:
        try:
            kind, payload, ctx = self._results.get_nowait()
        except queue.Empty:
            return
        self._retrain_thread = None
        event_id = ctx["event_id"]
        if kind == "error" or payload.decision == lifecycle.BLOCKED:
            reason = str(payload) if kind == "error" else payload.reason
            self.metrics.retrains.labels("failed").inc()
            self.emit("TRAIN", "FAILED", event_id=event_id, details={"reason": reason})
            self._cooldown = policy.DRIFT_COOLDOWN_EVENTS
            return
        outcome = payload
        self.emit("TRAIN", "DONE", event_id=event_id, details={
            "candidate_version": outcome.candidate_version, "data": ctx["data"],
            "label_cutoff": outcome.manifest.get("trained_through"),
            "mlflow_run_id": outcome.mlflow_run_id, "mlflow_error": outcome.mlflow_error})
        gate = outcome.gate.as_dict() if outcome.gate else {}
        self.emit("QUALITY_CHECK", "PASSED" if outcome.promoted else "FAILED",
                  event_id=event_id, details={
                      "candidate": outcome.candidate_version,
                      "incumbent": ctx["old_version"], "gate": gate,
                      "criteria": {"min_rows": policy.GATE_MIN_ROWS,
                                   "baseline_margin": policy.GATE_BASELINE_MARGIN,
                                   "incumbent_factor": policy.GATE_INCUMBENT_FACTOR}})
        if outcome.promoted:
            self._reload_model()
            self.tracker.on_promotion()
            self.pending_retrain = False
            self.change_as_of = self._streak_start = None
            self.metrics.retrains.labels("promoted").inc()
            self.metrics.drift_detected.set(0)
            self.metrics.safe_mode.set(0)
            self.emit("PROMOTE", "PROMOTED", event_id=event_id, details={
                "old_version": ctx["old_version"], "new_version": outcome.candidate_version,
                "new_model_sha256": outcome.manifest.get("model_sha256"),
                "serving_version": self.model_version,
                "serving_confirmed": self.model_version == outcome.candidate_version})
        else:
            self.metrics.retrains.labels("rejected").inc()
            self._cooldown = policy.DRIFT_COOLDOWN_EVENTS
            self.emit("REJECT", "REJECTED", event_id=event_id, details={
                "candidate": outcome.candidate_version, "serving_version": self.model_version,
                "failed_checks": outcome.gate.failed_checks if outcome.gate else [],
                "reason": outcome.reason, "safe_mode_kept": self.safe_mode})
        self._guarded("STATE", event_id, self._save_state)

    # ---- evidence delivery -----------------------------------------------------------
    def flush_evidence(self, limit: int = 20) -> int:
        """Send due evidence. Never called inside prediction handling."""
        if not self.settings.is_replay or self.client is None:
            return 0
        now = utc_now()
        sent = 0
        for row in self.store.due_evidence(self.session_id, now, limit):
            res = self.client.post_evidence(row["payload_json"], deadline=self._evidence_deadline)
            self.store.log_receipt(payload=row["payload"], http_status=res.status,
                                   receipt=res.body if res.ok else None, error=res.error)
            if res.ok:  # any 2xx means delivered, even with an empty body
                self.store.evidence_done(self.session_id, row["evidence_id"],
                                         res.body or {"status": "ACCEPTED"})
                sent += 1
                continue
            past = (self._evidence_deadline is not None
                    and self.client.server_now() >= self._evidence_deadline)
            if res.gave_up == GAVE_UP_FINAL_STATUS or past:
                self.store.evidence_dead(self.session_id, row["evidence_id"],
                                         res.error or "deadline passed")
            else:
                wait = min(60, 2 ** min(int(row["attempts"]) + 1, 6))
                nxt = (datetime.now(timezone.utc) + timedelta(seconds=wait)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ")
                self.store.evidence_retry(self.session_id, row["evidence_id"], nxt,
                                          res.error or "retry")
        counts = self.store.evidence_counts(self.session_id)
        self.metrics.evidence_pending.set(counts.get(PENDING, 0))
        return sent

    # ---- long-running loop -----------------------------------------------------------
    def run(self, stop: threading.Event) -> None:
        """Poll until stopped; deliver evidence in the background."""
        worker = threading.Thread(target=self._evidence_loop, args=(stop,), daemon=True)
        worker.start()
        while not stop.is_set():
            try:
                wait = self.tick()
            except Exception as exc:  # keep listening whatever happens
                self.state = S_ERROR
                self._error_once("TICK_FAILED", self.last_event_id,
                                 {"error": f"{type(exc).__name__}: {exc}"})
                wait = self.settings.poll_seconds
            if self.finished:
                stop.wait(max(wait, 1.0))
                continue
            stop.wait(wait)

    def _evidence_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.flush_evidence()
            except Exception:  # evidence delivery must never take the agent down
                pass
            stop.wait(2.0)


def accepted(store: Store, session_id: str, event_id: str) -> bool:
    row = store.get_decision(session_id, event_id)
    return bool(row and row["status"] == ACCEPTED)


__all__ = ["Agent", "accepted", "dumps_payload"]

