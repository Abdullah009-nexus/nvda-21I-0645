"""Persist-then-send, identical retries, and the retry policy (no network, no real sleeping)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
import requests

from nvda import store as store_mod
from nvda.client import (GAVE_UP_DEADLINE, GAVE_UP_EXHAUSTED, GAVE_UP_FINAL_STATUS,
                         MarketClient)
from nvda.store import ACCEPTED, PENDING, Store, dumps_payload

TOKEN = "tok-SECRET-123"
NOW = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
RECEIPT = {"receipt_id": "a" * 32, "accepted_at": "2026-12-05T10:00:01Z", "status": "ACCEPTED"}


class FakeResponse:
    def __init__(self, status: int, body: dict | None = None, headers: dict | None = None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeTransport:
    """Plays back a script of responses or exceptions and records what was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[dict] = []

    def request(self, method, url, *, headers, data, params, timeout):
        self.calls.append({"method": method, "url": url, "headers": headers, "data": data,
                           "params": params})
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def make_client(script):
    sleeps: list[float] = []
    transport = FakeTransport(script)
    client = MarketClient("https://api.example/", TOKEN, transport=transport,
                          clock=lambda: NOW, sleep=sleeps.append)
    return client, transport, sleeps


def payload(event_id="evt-0001", p=0.55):
    return {"schema_version": "1.0", "roll_no": "21I-0645", "session_id": "s1",
            "event_id": event_id, "status": "PREDICTED", "probability_up": p}


# ---- client retry policy ----------------------------------------------------------------
def test_success_sends_bearer_and_json_headers():
    client, transport, sleeps = make_client([FakeResponse(201, RECEIPT)])
    result = client.post_prediction(dumps_payload(payload()), deadline=NOW + timedelta(seconds=90))
    assert result.ok and result.status == 201 and result.body == RECEIPT
    call = transport.calls[0]
    assert call["url"] == "https://api.example/v1/predictions"
    assert call["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert call["headers"]["Content-Type"] == "application/json"
    assert sleeps == []


def test_503_is_retried_with_the_identical_body():
    client, transport, sleeps = make_client(
        [FakeResponse(503, {"error_code": "UNAVAILABLE", "message": "x"}),
         FakeResponse(503, None), FakeResponse(200, RECEIPT)])
    body = dumps_payload(payload())
    result = client.post_prediction(body, deadline=NOW + timedelta(seconds=90))
    assert result.ok and result.status == 200 and result.attempts == 3
    assert [c["data"] for c in transport.calls] == [body, body, body]
    assert sleeps == [0.5, 1.0]  # exponential backoff without Retry-After


def test_429_honours_retry_after():
    client, _, sleeps = make_client(
        [FakeResponse(429, {"error_code": "RATE_LIMITED", "message": "x"},
                      {"Retry-After": "2"}), FakeResponse(201, RECEIPT)])
    result = client.post_prediction(dumps_payload(payload()),
                                    deadline=NOW + timedelta(seconds=90))
    assert result.ok and sleeps == [2.0]


@pytest.mark.parametrize("status", [401, 403, 409, 422, 400, 500])
def test_final_statuses_are_never_retried(status):
    client, transport, sleeps = make_client(
        [FakeResponse(status, {"error_code": "X", "message": "y"}), FakeResponse(201, RECEIPT)])
    result = client.post_prediction(dumps_payload(payload()),
                                    deadline=NOW + timedelta(seconds=90))
    assert not result.ok and result.status == status
    assert result.gave_up == GAVE_UP_FINAL_STATUS
    assert len(transport.calls) == 1 and sleeps == []


def test_network_error_is_retried_and_token_is_scrubbed():
    client, transport, _ = make_client(
        [requests.ConnectionError(f"failed for header Bearer {TOKEN}"),
         FakeResponse(201, RECEIPT)])
    seen: list[str | None] = []
    result = client.post_prediction(
        dumps_payload(payload()), deadline=NOW + timedelta(seconds=90),
        on_attempt=lambda n, status, body, error: seen.append(error))
    assert result.ok and len(transport.calls) == 2
    assert seen[0] is not None and TOKEN not in seen[0] and "***" in seen[0]


def test_never_sleeps_past_the_deadline():
    client, transport, sleeps = make_client(
        [FakeResponse(503, None), FakeResponse(503, None), FakeResponse(503, None)])
    result = client.post_prediction(dumps_payload(payload()),
                                    deadline=NOW + timedelta(seconds=1))
    # first wait 0.5s fits inside the 1s window, the second (1.0s) does not
    assert result.gave_up == GAVE_UP_DEADLINE
    assert sleeps == [0.5]
    assert len(transport.calls) == 2


def test_retry_after_longer_than_the_window_gives_up_at_once():
    client, transport, sleeps = make_client(
        [FakeResponse(429, None, {"Retry-After": "60"}), FakeResponse(201, RECEIPT)])
    result = client.post_prediction(dumps_payload(payload()),
                                    deadline=NOW + timedelta(seconds=10))
    assert result.gave_up == GAVE_UP_DEADLINE and sleeps == [] and len(transport.calls) == 1


def test_exhausted_attempts_are_reported():
    client, _, _ = make_client([FakeResponse(503, None)] * 3)
    result = client.send("POST", "/v1/predictions", body="{}", max_attempts=3,
                         deadline=NOW + timedelta(hours=1))
    assert result.gave_up == GAVE_UP_EXHAUSTED and result.attempts == 3


def test_server_date_header_moves_the_deadline_clock():
    # server clock is 60 s ahead of ours: a deadline 30 s away (server time) has already passed
    ahead = (NOW + timedelta(seconds=60)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    client, _, sleeps = make_client(
        [FakeResponse(200, {"phase": "OPEN"}, {"Date": ahead}),
         FakeResponse(503, None), FakeResponse(201, RECEIPT)])
    client.get_session()
    result = client.post_prediction(dumps_payload(payload()),
                                    deadline=NOW + timedelta(seconds=30))
    assert result.gave_up == GAVE_UP_DEADLINE and sleeps == []


# ---- store: persist before send, restart safety -----------------------------------------
def test_first_payload_wins_for_an_event(tmp_path):
    store = Store(tmp_path)
    first = store.save_pending("s1", "evt-0001", payload(p=0.55))
    second = store.save_pending("s1", "evt-0001", payload(p=0.91))
    assert second["payload"]["probability_up"] == 0.55
    assert second["payload_json"] == first["payload_json"]
    assert second["status"] == PENDING


def test_accepted_decision_survives_restart_and_cannot_be_replaced(tmp_path):
    store = Store(tmp_path)
    store.save_pending("s1", "evt-0001", payload(p=0.55))
    store.mark_accepted("s1", "evt-0001", RECEIPT)
    store.close()

    reopened = Store(tmp_path)
    row = reopened.get_decision("s1", "evt-0001")
    assert row["status"] == ACCEPTED and row["receipt"] == RECEIPT
    again = reopened.save_pending("s1", "evt-0001", payload(p=0.10))
    assert again["payload"]["probability_up"] == 0.55 and again["status"] == ACCEPTED


def test_pending_decision_is_resent_byte_identical_after_restart(tmp_path):
    store = Store(tmp_path)
    stored = store.save_pending("s1", "evt-0001", payload())
    store.close()
    reopened = Store(tmp_path)
    pending = reopened.pending_decisions("s1")
    assert len(pending) == 1 and pending[0]["payload_json"] == stored["payload_json"]


def test_a_decision_is_only_accepted_with_a_receipt(tmp_path):
    store = Store(tmp_path)
    store.save_pending("s1", "evt-0001", payload())
    with pytest.raises(ValueError):
        store.mark_accepted("s1", "evt-0001", {})
    assert store.get_decision("s1", "evt-0001")["status"] == PENDING


def test_attempt_numbers_count_up(tmp_path):
    store = Store(tmp_path)
    store.save_pending("s1", "evt-0001", payload())
    assert [store.next_attempt("s1", "evt-0001") for _ in range(3)] == [1, 2, 3]


def test_prediction_log_has_the_required_fields_and_no_token(tmp_path):
    store = Store(tmp_path)
    store.log_attempt(roll_no="21I-0645", session_id="s1", event_id="evt-0001", attempt_no=1,
                      payload=payload(), http_status=None, receipt=None, error="timeout")
    store.log_attempt(roll_no="21I-0645", session_id="s1", event_id="evt-0001", attempt_no=2,
                      payload=payload(), http_status=201, receipt=RECEIPT, error=None)
    lines = store.predictions_log.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 2
    required = {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
                "http_status", "receipt", "error"}
    assert all(required <= set(row) for row in rows)
    assert rows[0]["http_status"] is None and rows[1]["receipt"] == RECEIPT
    assert TOKEN not in store.predictions_log.read_text(encoding="utf-8")


def test_event_and_receipt_logs_have_the_required_fields(tmp_path):
    store = Store(tmp_path)
    store.log_event(roll_no="21I-0645", session_id="s1", event_id=None, action="TRAIN",
                    outcome="STARTED", model_version=None, details={"rows": 1000})
    store.log_receipt(payload={"evidence_id": "e1"}, http_status=201, receipt=RECEIPT, error=None)
    event = json.loads(store.events_log.read_text(encoding="utf-8"))
    receipt = json.loads(store.receipts_log.read_text(encoding="utf-8"))
    assert {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome",
            "model_version", "details"} <= set(event)
    assert {"payload", "http_status", "receipt", "timestamp_utc", "error"} <= set(receipt)


# ---- store: evidence outbox, bars, forecasts --------------------------------------------
def test_evidence_is_queued_once_and_survives_restart(tmp_path):
    store = Store(tmp_path)
    assert store.enqueue_evidence("s1", "e1", {"evidence_id": "e1"}) is True
    assert store.enqueue_evidence("s1", "e1", {"evidence_id": "e1", "x": 1}) is False
    store.close()
    reopened = Store(tmp_path)
    due = reopened.due_evidence("s1", "2999-01-01T00:00:00Z")
    assert len(due) == 1 and due[0]["payload"] == {"evidence_id": "e1"}


def test_evidence_retry_is_not_due_until_its_time(tmp_path):
    store = Store(tmp_path)
    store.enqueue_evidence("s1", "e1", {"evidence_id": "e1"})
    store.evidence_retry("s1", "e1", "2030-01-01T00:00:00Z", "HTTP 503")
    assert store.due_evidence("s1", "2029-12-31T23:59:59Z") == []
    assert len(store.due_evidence("s1", "2030-01-01T00:00:00Z")) == 1
    store.evidence_done("s1", "e1", RECEIPT)
    assert store.due_evidence("s1", "2999-01-01T00:00:00Z") == []
    assert store.evidence_counts("s1") == {store_mod.SENT: 1}


def bar(date, close=10.0, volume=100):
    return {"date": date, "open": close, "high": close + 1, "low": close - 1,
            "close": close, "volume": volume}


def test_merge_bars_latest_snapshot_wins_and_reports_changes(tmp_path):
    store = Store(tmp_path)
    assert store.merge_bars([bar("2026-01-02"), bar("2026-01-05")]) == 2
    assert store.merge_bars([bar("2026-01-02"), bar("2026-01-05")]) == 0
    # a repaired earlier bar arrives with the next snapshot
    assert store.merge_bars([bar("2026-01-02", close=11.0), bar("2026-01-05"),
                             bar("2026-01-06")]) == 2
    history = store.history()
    assert [b["date"] for b in history] == ["2026-01-02", "2026-01-05", "2026-01-06"]
    assert history[0]["close"] == 11.0


def test_forecasts_settle_with_ties_as_down(tmp_path):
    store = Store(tmp_path)
    kw = {"session_id": "s1", "baseline_p": 0.5, "model_version": "v1", "probability_up": 0.6}
    store.record_forecast(event_id="e1", as_of="2026-01-02", target_date="2026-01-05", **kw)
    store.record_forecast(event_id="e2", as_of="2026-01-05", target_date="2026-01-06", **kw)
    store.record_forecast(event_id="e3", as_of="2026-01-06", target_date="2026-01-07", **kw)
    closes = {"2026-01-02": 10.0, "2026-01-05": 11.0, "2026-01-06": 11.0}
    assert store.settle_forecasts("s1", closes) == 2  # e3 target not visible yet
    outcomes = {r["event_id"]: r["outcome"] for r in store.matured_forecasts("s1", 10)}
    assert outcomes == {"e1": 1, "e2": 0}
    assert store.settle_forecasts("s1", closes) == 0  # already settled, nothing new

def test_forecast_keeps_what_the_model_said_apart_from_what_was_served(tmp_path):
    store = Store(tmp_path)
    store.record_forecast(session_id="s1", event_id="e1", as_of="2026-01-02",
                          target_date="2026-01-05", probability_up=0.5, baseline_p=0.5,
                          model_version="baseline", model_p=0.8)
    store.settle_forecasts("s1", {"2026-01-02": 10.0, "2026-01-05": 11.0})
    row = store.matured_forecasts("s1", 5)[0]
    assert row["probability_up"] == 0.5 and row["model_p"] == 0.8 and row["outcome"] == 1


def test_retry_after_is_honoured_in_full_when_it_fits_before_the_deadline():
    client, _, sleeps = make_client(
        [FakeResponse(429, None, {"Retry-After": "45"}), FakeResponse(201, RECEIPT)])
    result = client.post_prediction(dumps_payload(payload()),
                                    deadline=NOW + timedelta(seconds=90))
    assert result.ok and sleeps == [45.0]
