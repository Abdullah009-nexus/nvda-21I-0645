"""Student-side mock of the instructor market API (replay mode).

Run:  python -m mock.market_mock   (env MOCK_HOST, MOCK_PORT; default 127.0.0.1:8001)

The mock serves the contract routes under /v1 (bearer auth) and an unauthenticated
scenario/admin API under /_mock/ so tests and demos can drive sessions, malformed
data, drift-like shifts and transient faults.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

Bar = dict[str, Any]

MAX_EVIDENCE_BYTES = 65536
EVIDENCE_GRACE_SECONDS = 600
ABSTAIN_REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
AGENT_ACTIONS = {
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
    "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR",
}
PREDICTION_KEYS = {
    "schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
    "status", "direction", "probability_up", "model_version", "model_sha256",
    "trained_through", "data_sha256", "drift_detected", "reason_code",
}
EVIDENCE_KEYS = {
    "schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
    "action", "outcome", "model_version", "details",
}
MALFORMED = {"null_close", "duplicate_date", "negative_volume", "bad_ohlc"}
FAULT_ENDPOINTS = {"predictions", "agent-events", "session", "bars"}


# --------------------------------------------------------------------------- helpers


def utc_str(dt: datetime) -> str:
    """RFC3339 UTC with a trailing Z."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_ts(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def generate_bars(n: int = 400, seed: int = 42, start: date = date(2016, 1, 4)) -> list[Bar]:
    """Deterministic NVDA-like random walk over consecutive business days."""
    rng = random.Random(seed)
    bars: list[Bar] = []
    day = start
    prev_close = 30.0
    while len(bars) < n:
        if day.weekday() < 5:
            close = round(prev_close * math.exp(rng.gauss(0.001, 0.02)), 4)
            open_ = round(prev_close * (1 + rng.gauss(0, 0.003)), 4)
            high = round(max(open_, close) * (1 + abs(rng.gauss(0, 0.006))), 4)
            low = round(min(open_, close) * (1 - abs(rng.gauss(0, 0.006))), 4)
            volume = int(4e7 * math.exp(rng.gauss(0, 0.3)))
            bars.append(
                {"date": day.isoformat(), "open": open_, "high": high, "low": low,
                 "close": close, "volume": volume}
            )
            prev_close = close
        day += timedelta(days=1)
    return bars


def load_csv_bars(path: str) -> list[Bar]:
    """Load date,open,high,low,close,volume rows (extra columns ignored)."""
    out: list[Bar] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.append(
                {"date": row["date"], "open": float(row["open"]), "high": float(row["high"]),
                 "low": float(row["low"]), "close": float(row["close"]),
                 "volume": int(float(row["volume"]))}
            )
    out.sort(key=lambda b: b["date"])
    return out


@dataclass
class MockConfig:
    token: str = "test-token"
    roll_no: str = "21I-0645"
    session_id: str = "mock-session"
    event_window_seconds: int = 90
    bars: list[Bar] | None = None
    csv_path: str | None = None
    warmup_rows: int = 300
    poll_seconds: int = 1
    enforce_evidence_deadline: bool = False
    timeout_sleep_seconds: float = 0.2
    clock: Callable[[], datetime] | None = None

    def resolve_bars(self) -> list[Bar]:
        if self.bars is not None:
            return copy.deepcopy(self.bars)
        if self.csv_path:
            return load_csv_bars(self.csv_path)
        return generate_bars()

    def now(self) -> datetime:
        return self.clock() if self.clock else datetime.now(timezone.utc)


class ApiError(Exception):
    """Raised anywhere to produce the standard {"error_code","message"} body."""

    def __init__(self, status: int, code: str, message: str,
                 headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}


# --------------------------------------------------------------------------- state


class MockState:
    """All mutable server state, protected by a single lock."""

    def __init__(self, config: MockConfig) -> None:
        self.config = config
        self.lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        cfg = self.config
        self.original: list[Bar] = cfg.resolve_bars()
        self.live: list[Bar] = copy.deepcopy(self.original)  # bars after persistent shifts
        self.warmup = min(cfg.warmup_rows, len(self.live))
        self.cursor = self.warmup - 1  # index of last released bar (as_of)
        self.phase = "WAITING"
        self.event_n = 0
        self.event_id: str | None = None
        self.release_time: datetime | None = None
        self.snapshots: dict[str, list[Bar]] = {}
        self.accepted_predictions: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.accepted_evidence: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.received: dict[str, list[dict[str, Any]]] = {"predictions": [], "evidence": []}
        self.faults: dict[str, deque[dict[str, Any]]] = {k: deque() for k in FAULT_ENDPOINTS}
        self.finished_at: datetime | None = None

    # -- session ---------------------------------------------------------------
    def as_of(self) -> str | None:
        if self.phase == "WAITING":
            return None
        return self.live[self.cursor]["date"]

    def next_session(self) -> str | None:
        if self.phase not in ("OPEN", "CLOSED"):
            return None
        nxt = self.cursor + 1
        if nxt < len(self.live):
            return self.live[nxt]["date"]
        # Last bar of the data set: fall back to the next weekday.
        d = date.fromisoformat(self.live[self.cursor]["date"]) + timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        return d.isoformat()

    def deadline(self) -> datetime | None:
        if self.phase not in ("OPEN", "CLOSED") or self.release_time is None:
            return None
        return self.release_time + timedelta(seconds=self.config.event_window_seconds)

    def evidence_deadline(self) -> datetime | None:
        if self.phase == "WAITING":
            return None
        if self.phase == "FINISHED":
            return self.config.now() + timedelta(seconds=EVIDENCE_GRACE_SECONDS)
        assert self.release_time is not None
        return self.release_time + timedelta(
            seconds=self.config.event_window_seconds + EVIDENCE_GRACE_SECONDS
        )

    def session_json(self) -> dict[str, Any]:
        dl = self.deadline()
        evd = self.evidence_deadline()
        open_like = self.phase in ("OPEN", "CLOSED")
        return {
            "session_id": self.config.session_id,
            "symbol": "NVDA",
            "mode": "REPLAY",
            "phase": self.phase,
            "as_of": self.as_of(),
            "next_session": self.next_session(),
            "event_id": self.event_id if open_like else None,
            "deadline_utc": utc_str(dl) if (open_like and dl) else None,
            "poll_seconds": self.config.poll_seconds,
            "evidence_deadline_utc": utc_str(evd) if evd else None,
        }

    # -- bars ------------------------------------------------------------------
    def served_bars(self) -> list[Bar]:
        if self.phase == "WAITING":
            return self.live[: self.warmup]
        if self.event_id in self.snapshots:
            return self.snapshots[self.event_id]
        return self.live[: self.cursor + 1]

    # -- scenario machinery ----------------------------------------------------
    def _apply_shift(self, kind: str, value: float, start: int) -> None:
        """Rebuild live[start:] from shifted closes, keeping OHLC valid."""
        if kind == "volume_shift":
            for b in self.live[start:]:
                b["volume"] = max(0, int(b["volume"] * value))
            return
        prev_new = self.live[start - 1]["close"]
        prev_old = prev_new
        for j in range(start, len(self.live)):
            b = self.live[j]
            old_close, old_open = b["close"], b["open"]
            lo_ref, hi_ref = min(old_open, old_close), max(old_open, old_close)
            ratio_open = old_open / prev_old
            ratio_hi = b["high"] / hi_ref
            ratio_lo = b["low"] / lo_ref
            if kind == "vol_shift":
                new_close = prev_new * math.exp(math.log(old_close / prev_old) * value)
            else:  # return_shift
                new_close = prev_new * (old_close / prev_old + value)
            new_close = max(new_close, 0.01)
            new_open = max(prev_new * ratio_open, 0.01)
            b["open"] = round(new_open, 4)
            b["close"] = round(new_close, 4)
            b["high"] = round(max(new_open, new_close) * ratio_hi, 4)
            b["low"] = round(min(new_open, new_close) * ratio_lo, 4)
            prev_old, prev_new = old_close, b["close"]

    def _repair_previous(self) -> None:
        """Correct an earlier bar in the window (latest snapshot is authoritative)."""
        idx = max(self.cursor - 5, 0)
        b = self.live[idx]
        b["close"] = round(b["close"] * 1.02, 4)
        b["high"] = round(max(b["high"], b["close"], b["open"]), 4)

    def advance(self, scenario: str | None) -> None:
        kind, value = None, None
        if scenario and scenario != "clean":
            kind, _, raw = scenario.partition(":")
            if kind in ("vol_shift", "volume_shift", "return_shift"):
                try:
                    value = float(raw)
                except ValueError as exc:
                    raise ApiError(422, "INVALID_SCENARIO", f"bad scenario {scenario!r}") from exc
            elif kind not in MALFORMED and kind != "repair_previous":
                raise ApiError(422, "INVALID_SCENARIO", f"unknown scenario {scenario!r}")
        if self.cursor + 1 >= len(self.live):
            self.phase = "FINISHED"
            self.event_id = None
            self.finished_at = self.config.now()
            return
        self.cursor += 1
        self.event_n += 1
        self.event_id = f"evt-{self.event_n:04d}"
        self.release_time = self.config.now()
        self.phase = "OPEN"
        if kind in ("vol_shift", "volume_shift", "return_shift") and value is not None:
            self._apply_shift(kind, value, self.cursor)
        elif kind == "repair_previous":
            self._repair_previous()
        snap = copy.deepcopy(self.live[: self.cursor + 1])
        last = snap[-1]
        if kind == "null_close":
            last["close"] = None
        elif kind == "duplicate_date":
            snap.append(copy.deepcopy(last))
        elif kind == "negative_volume":
            last["volume"] = -abs(int(last["volume"])) - 1
        elif kind == "bad_ohlc":
            last["high"] = round(last["low"] - 0.5, 4)
        self.snapshots[self.event_id] = snap


# --------------------------------------------------------------------------- validation


def _loads(raw: bytes) -> Any:
    def reject(const: str) -> Any:
        raise ValueError(f"non-finite constant {const}")

    return json.loads(raw.decode("utf-8"), parse_constant=reject)


def validate_prediction(p: Any) -> str | None:
    """Return an error message, or None when the payload is schema-valid."""
    if not isinstance(p, dict):
        return "body must be a JSON object"
    missing = PREDICTION_KEYS - p.keys()
    extra = p.keys() - PREDICTION_KEYS
    if missing or extra:
        return f"keys mismatch: missing={sorted(missing)} unknown={sorted(extra)}"
    if p["schema_version"] != "1.0":
        return "schema_version must be '1.0'"
    for k in ("roll_no", "session_id", "event_id", "model_version", "model_sha256",
              "data_sha256"):
        if not isinstance(p[k], str) or not p[k]:
            return f"{k} must be a non-empty string"
    if p["symbol"] != "NVDA":
        return "symbol must be NVDA"
    for k in ("as_of", "target_date", "trained_through"):
        if not _is_date(p[k]):
            return f"{k} must be an ISO date"
    if p["trained_through"] > p["as_of"]:
        return "trained_through must not exceed as_of"
    if not isinstance(p["drift_detected"], bool):
        return "drift_detected must be boolean"
    status, prob, direction, reason = (
        p["status"], p["probability_up"], p["direction"], p["reason_code"])
    if status == "PREDICTED":
        if isinstance(prob, bool) or not isinstance(prob, (int, float)):
            return "probability_up must be a number"
        if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
            return "probability_up must be finite and within [0, 1]"
        if direction != ("UP" if prob > 0.5 else "DOWN"):
            return "direction does not match probability_up (UP iff > 0.5)"
        if reason is not None and not isinstance(reason, str):
            return "reason_code must be a string or null"
    elif status == "ABSTAINED":
        if direction is not None or prob is not None:
            return "ABSTAINED requires null direction and probability_up"
        if reason not in ABSTAIN_REASONS:
            return f"reason_code must be one of {sorted(ABSTAIN_REASONS)}"
    else:
        return "status must be PREDICTED or ABSTAINED"
    return None


def validate_evidence(e: Any) -> str | None:
    if not isinstance(e, dict):
        return "body must be a JSON object"
    missing = EVIDENCE_KEYS - e.keys()
    extra = e.keys() - EVIDENCE_KEYS
    if missing or extra:
        return f"keys mismatch: missing={sorted(missing)} unknown={sorted(extra)}"
    if e["schema_version"] != "1.0":
        return "schema_version must be '1.0'"
    for k in ("roll_no", "session_id"):
        if not isinstance(e[k], str) or not e[k]:
            return f"{k} must be a non-empty string"
    if e["event_id"] is not None and not isinstance(e["event_id"], str):
        return "event_id must be a string or null"
    if not isinstance(e["evidence_id"], str) or not 0 < len(e["evidence_id"]) <= 128:
        return "evidence_id must be a non-empty string of at most 128 chars"
    if not _is_ts(e["timestamp_utc"]):
        return "timestamp_utc must be an RFC3339 timestamp"
    if e["action"] not in AGENT_ACTIONS:
        return "unknown action"
    if not isinstance(e["outcome"], str) or not e["outcome"]:
        return "outcome must be a non-empty string"
    if e["model_version"] is not None and not isinstance(e["model_version"], str):
        return "model_version must be a string or null"
    if not isinstance(e["details"], dict):
        return "details must be an object"
    return None


# --------------------------------------------------------------------------- app


def create_app(config: MockConfig | None = None) -> FastAPI:
    cfg = config or MockConfig()
    state = MockState(cfg)
    app = FastAPI(title="NVDA market mock")
    app.state.mock = state
    app.state.config = cfg

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse({"error_code": exc.code, "message": exc.message},
                            status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error_code": "VALIDATION_ERROR", "message": str(exc.errors())[:300]},
                            status_code=422)

    def auth(authorization: str | None = Header(default=None)) -> None:
        if authorization != f"Bearer {cfg.token}":
            raise ApiError(401, "UNAUTHORIZED", "missing or invalid bearer token")

    def inject_fault(endpoint: str) -> None:
        """Consume one scripted fault (if any) for this endpoint."""
        with state.lock:
            queue = state.faults[endpoint]
            fault = queue.popleft() if queue else None
        if fault is None:
            return
        if fault.get("status") == "timeout":
            time.sleep(cfg.timeout_sleep_seconds)
            raise ApiError(503, "TIMEOUT", "simulated timeout")
        status = int(fault["status"])
        headers = {}
        if status in (429, 503) and fault.get("retry_after") is not None:
            headers["Retry-After"] = str(fault["retry_after"])
        raise ApiError(status, f"INJECTED_{status}", "injected fault", headers)

    def guard(endpoint: str) -> Callable[..., None]:
        def dep(authorization: str | None = Header(default=None)) -> None:
            auth(authorization)
            inject_fault(endpoint)

        return dep

    # -- contract routes ---------------------------------------------------------
    @app.get("/v1/session", dependencies=[Depends(guard("session"))])
    def get_session() -> dict[str, Any]:
        with state.lock:
            return state.session_json()

    @app.get("/v1/bars", dependencies=[Depends(guard("bars"))])
    def get_bars(limit: int = Query(default=300, ge=1, le=1500)) -> dict[str, Any]:
        with state.lock:
            open_like = state.phase in ("OPEN", "CLOSED")
            return {
                "session_id": cfg.session_id,
                "event_id": state.event_id if open_like else None,
                "as_of": state.as_of(),
                "bars": copy.deepcopy(state.served_bars()[-limit:]),
            }

    def record(kind: str, payload: Any, status: int, body: dict[str, Any]) -> None:
        state.received[kind].append(
            {"payload": copy.deepcopy(payload), "status_code": status, "body": body})

    def respond(kind: str, payload: Any, status: int, body: dict[str, Any],
                ) -> JSONResponse:
        record(kind, payload, status, body)
        return JSONResponse(body, status_code=status)

    def reject(kind: str, payload: Any, status: int, code: str, msg: str) -> JSONResponse:
        return respond(kind, payload, status, {"error_code": code, "message": msg})

    def receipt() -> dict[str, Any]:
        return {"receipt_id": uuid.uuid4().hex, "accepted_at": utc_str(cfg.now()),
                "status": "ACCEPTED"}

    @app.post("/v1/predictions", dependencies=[Depends(guard("predictions"))])
    async def post_prediction(request: Request) -> JSONResponse:
        raw = await request.body()
        with state.lock:
            try:
                p = _loads(raw)
            except ValueError:
                return reject("predictions", None, 422, "INVALID_JSON", "body is not valid JSON")
            msg = validate_prediction(p)
            if msg:
                return reject("predictions", p, 422, "INVALID_PAYLOAD", msg)
            if p["roll_no"] != cfg.roll_no:
                return reject("predictions", p, 403, "FORBIDDEN", "roll_no does not match token")
            if p["session_id"] != cfg.session_id:
                return reject("predictions", p, 403, "FORBIDDEN", "session_id mismatch")
            key = (p["session_id"], p["roll_no"], p["event_id"])
            prior = state.accepted_predictions.get(key)
            if prior is not None:
                if prior["payload"] == p:
                    return respond("predictions", p, 200, prior["receipt"])
                return reject("predictions", p, 409, "CONFLICT",
                              "different payload already accepted for this event")
            if state.phase != "OPEN" or p["event_id"] != state.event_id:
                return reject("predictions", p, 409, "EVENT_NOT_OPEN",
                              "event is not the current open event")
            dl = state.deadline()
            if dl is not None and cfg.now() > dl:
                return reject("predictions", p, 409, "DEADLINE_PASSED", "event deadline passed")
            rec = receipt()
            state.accepted_predictions[key] = {"payload": copy.deepcopy(p), "receipt": rec}
            return respond("predictions", p, 201, rec)

    @app.post("/v1/agent-events", dependencies=[Depends(guard("agent-events"))])
    async def post_evidence(request: Request) -> JSONResponse:
        raw = await request.body()
        if len(raw) > MAX_EVIDENCE_BYTES:
            with state.lock:
                return reject("evidence", None, 413, "PAYLOAD_TOO_LARGE",
                              f"body exceeds {MAX_EVIDENCE_BYTES} bytes")
        with state.lock:
            try:
                e = _loads(raw)
            except ValueError:
                return reject("evidence", None, 422, "INVALID_JSON", "body is not valid JSON")
            msg = validate_evidence(e)
            if msg:
                return reject("evidence", e, 422, "INVALID_PAYLOAD", msg)
            if e["roll_no"] != cfg.roll_no or e["session_id"] != cfg.session_id:
                return reject("evidence", e, 403, "FORBIDDEN", "identity mismatch")
            key = (e["session_id"], e["roll_no"], e["evidence_id"])
            prior = state.accepted_evidence.get(key)
            if prior is not None:
                if prior["payload"] == e:
                    return respond("evidence", e, 200, prior["receipt"])
                return reject("evidence", e, 409, "CONFLICT",
                              "evidence_id already used with a different payload")
            evd = state.evidence_deadline()
            if cfg.enforce_evidence_deadline and evd is not None and cfg.now() > evd:
                return reject("evidence", e, 409, "EVIDENCE_DEADLINE_PASSED",
                              "evidence deadline passed")
            rec = receipt()
            state.accepted_evidence[key] = {"payload": copy.deepcopy(e), "receipt": rec}
            return respond("evidence", e, 201, rec)

    # -- scenario / admin API ------------------------------------------------------
    async def _optional_json(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise ApiError(422, "INVALID_JSON", "body is not valid JSON") from exc
        if not isinstance(data, dict):
            raise ApiError(422, "INVALID_JSON", "body must be an object")
        return data

    @app.post("/_mock/advance")
    async def mock_advance(request: Request) -> dict[str, Any]:
        body = await _optional_json(request)
        with state.lock:
            if body.get("release_next_session", True) and state.phase != "FINISHED":
                state.advance(body.get("scenario"))
            return state.session_json()

    @app.post("/_mock/close")
    def mock_close() -> dict[str, Any]:
        with state.lock:
            if state.phase == "OPEN":
                state.phase = "CLOSED"
            return state.session_json()

    @app.post("/_mock/faults")
    async def mock_faults(request: Request) -> dict[str, Any]:
        body = await _optional_json(request)
        endpoint = body.get("endpoint")
        seq = body.get("sequence")
        if endpoint not in FAULT_ENDPOINTS or not isinstance(seq, list):
            raise ApiError(422, "INVALID_FAULTS", "need endpoint and sequence list")
        for item in seq:
            if not isinstance(item, dict) or item.get("status") not in (503, 429, 500, "timeout"):
                raise ApiError(422, "INVALID_FAULTS", "status must be 503, 429, 500 or 'timeout'")
        with state.lock:
            state.faults[endpoint].extend(seq)
            return {"endpoint": endpoint, "queued": len(state.faults[endpoint])}

    @app.get("/_mock/received")
    def mock_received() -> dict[str, Any]:
        with state.lock:
            preds, evid = state.received["predictions"], state.received["evidence"]
            return {
                "predictions": copy.deepcopy(preds),
                "evidence": copy.deepcopy(evid),
                "counts": {
                    "predictions": len(preds),
                    "evidence": len(evid),
                    "accepted_predictions": len(state.accepted_predictions),
                    "accepted_evidence": len(state.accepted_evidence),
                },
            }

    @app.post("/_mock/reset")
    def mock_reset() -> dict[str, Any]:
        with state.lock:
            state.reset()
            return state.session_json()

    return app


if __name__ == "__main__":
    import uvicorn

    # Demo configuration from the environment. MOCK_CSV replays real bars after MOCK_WARMUP rows.
    cfg = MockConfig(
        token=os.environ.get("MOCK_TOKEN", "test-token"),
        roll_no=os.environ.get("MOCK_ROLL_NO", "21I-0645"),
        session_id=os.environ.get("MOCK_SESSION_ID", "mock-session"),
        csv_path=os.environ.get("MOCK_CSV") or None,
        warmup_rows=int(os.environ.get("MOCK_WARMUP_ROWS", "300")),
        event_window_seconds=int(os.environ.get("MOCK_WINDOW_SECONDS", "90")),
        poll_seconds=int(os.environ.get("MOCK_POLL_SECONDS", "2")),
    )
    uvicorn.run(
        create_app(cfg),
        host=os.environ.get("MOCK_HOST", "127.0.0.1"),
        port=int(os.environ.get("MOCK_PORT", "8001")),
    )
