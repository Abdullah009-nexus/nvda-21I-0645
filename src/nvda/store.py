"""Durable local state for the agent.

Everything that must survive a restart lives here:

* ``decisions``: one frozen prediction payload per (session, event). The payload is written
  *before* it is sent. Once a row exists it is never replaced, so a retry or a restart can only
  resend the identical bytes, and an accepted event is never decided again.
* ``evidence``: an outbox of operational evidence waiting for delivery.
* ``bars``: valid price history, merged snapshot by snapshot (the latest snapshot wins for the
  dates it covers; rows that fail validation are never stored).
* ``forecasts``: what was served for each event, settled later when the outcome is visible.

The three JSON Lines logs required by the lab are written next to the database.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PENDING = "PENDING"
ACCEPTED = "ACCEPTED"
FAILED = "FAILED"
SENT = "SENT"
DEAD = "DEAD"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    session_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL,
    PRIMARY KEY (session_id, event_id)
);
CREATE TABLE IF NOT EXISTS evidence (
    session_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_utc TEXT NOT NULL,
    last_error TEXT,
    created_utc TEXT NOT NULL,
    PRIMARY KEY (session_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS bars (
    date TEXT PRIMARY KEY,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
    volume INTEGER NOT NULL,
    updated_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecasts (
    session_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    as_of TEXT NOT NULL,
    target_date TEXT NOT NULL,
    probability_up REAL NOT NULL,
    baseline_p REAL NOT NULL,
    model_p REAL,
    model_version TEXT,
    outcome INTEGER,
    PRIMARY KEY (session_id, event_id)
);
"""


def utc_now() -> str:
    """RFC 3339 UTC timestamp, second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dumps_payload(payload: dict[str, Any]) -> str:
    """The one serialisation used for every stored and sent body."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


class Store:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.root / "state.db", check_same_thread=False,
                                   isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(_SCHEMA)
        self.predictions_log = self.root / "predictions.jsonl"
        self.events_log = self.root / "agent_events.jsonl"
        self.receipts_log = self.root / "agent_receipts.jsonl"

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---- JSON Lines logs -------------------------------------------------------------
    def _append(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with self._lock, open(path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()

    def log_attempt(self, *, roll_no: str, session_id: str, event_id: str, attempt_no: int,
                    payload: dict[str, Any], http_status: int | None,
                    receipt: dict[str, Any] | None, error: str | None) -> None:
        self._append(self.predictions_log, {
            "timestamp_utc": utc_now(), "roll_no": roll_no, "session_id": session_id,
            "event_id": event_id, "attempt_no": attempt_no, "payload": payload,
            "http_status": http_status, "receipt": receipt, "error": error})

    def log_event(self, *, roll_no: str, session_id: str, event_id: str | None, action: str,
                  outcome: str, model_version: str | None, details: dict[str, Any]) -> None:
        self._append(self.events_log, {
            "timestamp_utc": utc_now(), "roll_no": roll_no, "session_id": session_id,
            "event_id": event_id, "action": action, "outcome": outcome,
            "model_version": model_version, "details": details})

    def recent_actions(self, n: int) -> list[str]:
        """The last ``n`` action names from the local agent log (newest last)."""
        try:
            lines = self.events_log.read_text(encoding="utf-8").splitlines()[-n:]
            return [json.loads(line)["action"] for line in lines]
        except (OSError, ValueError, KeyError):
            return []

    def log_receipt(self, *, payload: dict[str, Any], http_status: int | None,
                    receipt: dict[str, Any] | None, error: str | None) -> None:
        self._append(self.receipts_log, {
            "timestamp_utc": utc_now(), "payload": payload, "http_status": http_status,
            "receipt": receipt, "error": error})

    # ---- decisions -------------------------------------------------------------------
    def get_decision(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM decisions WHERE session_id=? AND event_id=?",
                (session_id, event_id)).fetchone()
        return self._decision(row)

    @staticmethod
    def _decision(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["payload_json"] = out["payload"]
        out["payload"] = json.loads(out["payload"])
        out["receipt"] = json.loads(out["receipt"]) if out["receipt"] else None
        return out

    def save_pending(self, session_id: str, event_id: str,
                     payload: dict[str, Any]) -> dict[str, Any]:
        """Freeze the payload for an event. If one exists already, that one wins."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO decisions (session_id, event_id, payload, status, "
                "created_utc) VALUES (?,?,?,?,?)",
                (session_id, event_id, dumps_payload(payload), PENDING, utc_now()))
            return self.get_decision(session_id, event_id)  # type: ignore[return-value]

    def next_attempt(self, session_id: str, event_id: str) -> int:
        with self._lock:
            self._db.execute(
                "UPDATE decisions SET attempts = attempts + 1 WHERE session_id=? AND event_id=?",
                (session_id, event_id))
            row = self._db.execute(
                "SELECT attempts FROM decisions WHERE session_id=? AND event_id=?",
                (session_id, event_id)).fetchone()
        return int(row["attempts"])

    def mark_accepted(self, session_id: str, event_id: str, receipt: dict[str, Any]) -> None:
        """Only a receipt can turn a decision into ACCEPTED."""
        if not receipt or not receipt.get("receipt_id"):
            raise ValueError("a decision is accepted only with a receipt")
        with self._lock:
            self._db.execute(
                "UPDATE decisions SET status=?, receipt=? WHERE session_id=? AND event_id=?",
                (ACCEPTED, json.dumps(receipt), session_id, event_id))

    def mark_failed(self, session_id: str, event_id: str) -> None:
        """The server finally refused this event (401/403/409/422); stop retrying it."""
        with self._lock:
            self._db.execute(
                "UPDATE decisions SET status=? WHERE session_id=? AND event_id=? AND status=?",
                (FAILED, session_id, event_id, PENDING))

    def pending_decisions(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM decisions WHERE session_id=? AND status=? ORDER BY created_utc",
                (session_id, PENDING)).fetchall()
        return [self._decision(r) for r in rows]  # type: ignore[misc]

    def latest_decision(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM decisions WHERE session_id=? ORDER BY created_utc DESC, "
                "rowid DESC LIMIT 1", (session_id,)).fetchone()
        return self._decision(row)

    # ---- evidence outbox -------------------------------------------------------------
    def enqueue_evidence(self, session_id: str, evidence_id: str,
                         payload: dict[str, Any]) -> bool:
        """Queue evidence once per evidence_id. Returns False if it was already queued."""
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO evidence (session_id, evidence_id, payload, status, "
                "next_attempt_utc, created_utc) VALUES (?,?,?,?,?,?)",
                (session_id, evidence_id, dumps_payload(payload), PENDING, utc_now(), utc_now()))
        return cur.rowcount == 1

    def due_evidence(self, session_id: str, now: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM evidence WHERE session_id=? AND status=? AND next_attempt_utc<=? "
                "ORDER BY created_utc, rowid LIMIT ?", (session_id, PENDING, now, limit)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["payload_json"] = item["payload"]
            item["payload"] = json.loads(item["payload"])
            out.append(item)
        return out

    def evidence_done(self, session_id: str, evidence_id: str, receipt: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE evidence SET status=?, receipt=?, attempts=attempts+1 "
                "WHERE session_id=? AND evidence_id=?",
                (SENT, json.dumps(receipt), session_id, evidence_id))

    def evidence_retry(self, session_id: str, evidence_id: str, next_attempt_utc: str,
                       error: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE evidence SET attempts=attempts+1, next_attempt_utc=?, last_error=? "
                "WHERE session_id=? AND evidence_id=?",
                (next_attempt_utc, error, session_id, evidence_id))

    def evidence_dead(self, session_id: str, evidence_id: str, error: str) -> None:
        """Permanent failure (4xx other than rate limiting) or the cutoff passed."""
        with self._lock:
            self._db.execute(
                "UPDATE evidence SET status=?, attempts=attempts+1, last_error=? "
                "WHERE session_id=? AND evidence_id=?", (DEAD, error, session_id, evidence_id))

    def evidence_counts(self, session_id: str) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute(
                "SELECT status, COUNT(*) AS n FROM evidence WHERE session_id=? GROUP BY status",
                (session_id,)).fetchall()
        return {r["status"]: int(r["n"]) for r in rows}

    # ---- bars ------------------------------------------------------------------------
    def merge_bars(self, clean_bars: list[dict[str, Any]]) -> int:
        """Overwrite stored bars with a snapshot's valid rows. Returns rows that changed."""
        changed = 0
        stamp = utc_now()
        with self._lock:
            self._db.execute("BEGIN")
            try:
                for bar in clean_bars:
                    row = (bar["date"], float(bar["open"]), float(bar["high"]),
                           float(bar["low"]), float(bar["close"]), int(bar["volume"]))
                    old = self._db.execute(
                        "SELECT open, high, low, close, volume FROM bars WHERE date=?",
                        (bar["date"],)).fetchone()
                    if old is not None and tuple(old) == row[1:]:
                        continue
                    self._db.execute(
                        "INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?)", (*row, stamp))
                    changed += 1
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        return changed

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT date, open, high, low, close, volume FROM bars ORDER BY date").fetchall()
        return [dict(r) for r in rows]

    # ---- forecasts -------------------------------------------------------------------
    def record_forecast(self, *, session_id: str, event_id: str, as_of: str, target_date: str,
                        probability_up: float, baseline_p: float, model_version: str | None,
                        model_p: float | None = None) -> None:
        """Remember what was served (``probability_up``) and what the model alone said.

        ``model_p`` is kept even while safe mode serves the baseline, so the model keeps being
        scored in the shadow and the performance monitor never goes blind.
        """
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO forecasts (session_id, event_id, as_of, target_date, "
                "probability_up, baseline_p, model_p, model_version) VALUES (?,?,?,?,?,?,?,?)",
                (session_id, event_id, as_of, target_date, probability_up, baseline_p, model_p,
                 model_version))

    def settle_forecasts(self, session_id: str, closes: dict[str, float]) -> int:
        """Set the outcome where both the as_of close and the target close are known.

        UP iff the target close is strictly greater than the as_of close (ties are DOWN).
        """
        settled = 0
        with self._lock:
            rows = self._db.execute(
                "SELECT event_id, as_of, target_date FROM forecasts "
                "WHERE session_id=? AND outcome IS NULL", (session_id,)).fetchall()
            for row in rows:
                start, end = closes.get(row["as_of"]), closes.get(row["target_date"])
                if start is None or end is None:
                    continue
                self._db.execute(
                    "UPDATE forecasts SET outcome=? WHERE session_id=? AND event_id=?",
                    (1 if end > start else 0, session_id, row["event_id"]))
                settled += 1
        return settled

    def matured_forecasts(self, session_id: str, limit: int) -> list[dict[str, Any]]:
        """The most recent settled forecasts, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM (SELECT * FROM forecasts WHERE session_id=? AND outcome IS NOT NULL"
                " ORDER BY target_date DESC LIMIT ?) ORDER BY target_date",
                (session_id, limit)).fetchall()
        return [dict(r) for r in rows]
