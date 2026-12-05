"""Contract tests for the student-side market mock (in-process, no sockets)."""

from __future__ import annotations

import copy
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mock.market_mock import MockConfig, create_app

AUTH = {"Authorization": "Bearer test-token"}
T0 = datetime(2024, 1, 2, 12, 0, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


def make(**kw: Any) -> tuple[TestClient, Clock]:
    clock = Clock()
    kw.setdefault("clock", clock)
    client = TestClient(create_app(MockConfig(**kw)))
    return client, clock


@pytest.fixture()
def env() -> tuple[TestClient, Clock]:
    return make()


def advance(c: TestClient, scenario: str | None = None) -> dict[str, Any]:
    r = c.post("/_mock/advance", json={"scenario": scenario})
    assert r.status_code == 200
    return r.json()


def pred(sess: dict[str, Any], **over: Any) -> dict[str, Any]:
    p: dict[str, Any] = {
        "schema_version": "1.0", "roll_no": "21I-0645", "session_id": sess["session_id"],
        "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
        "target_date": sess["next_session"], "status": "PREDICTED", "direction": "UP",
        "probability_up": 0.6, "model_version": "m1", "model_sha256": "a" * 64,
        "trained_through": sess["as_of"], "data_sha256": "b" * 64, "drift_detected": False,
        "reason_code": None,
    }
    p.update(over)
    return p


def evid(sess: dict[str, Any], **over: Any) -> dict[str, Any]:
    e: dict[str, Any] = {
        "schema_version": "1.0", "roll_no": "21I-0645", "session_id": sess["session_id"],
        "event_id": sess["event_id"], "evidence_id": "ev-1",
        "timestamp_utc": "2024-01-02T12:00:00Z", "action": "FETCH", "outcome": "ok",
        "model_version": None, "details": {"rows": 10},
    }
    e.update(over)
    return e


def post_pred(c: TestClient, p: dict[str, Any]) -> Any:
    return c.post("/v1/predictions", json=p, headers=AUTH)


def bars(c: TestClient, limit: int = 1500) -> list[dict[str, Any]]:
    r = c.get(f"/v1/bars?limit={limit}", headers=AUTH)
    assert r.status_code == 200
    return r.json()["bars"]


# ------------------------------------------------------------------ auth / session


def test_bad_or_missing_token_401(env):
    c, _ = env
    for path in ("/v1/session", "/v1/bars"):
        for headers in ({}, {"Authorization": "Bearer nope"}):
            r = c.get(path, headers=headers)
            assert r.status_code == 401
            assert set(r.json()) == {"error_code", "message"}
    assert c.post("/v1/predictions", json={}, headers={}).status_code == 401
    assert c.post("/v1/agent-events", json={}, headers={}).status_code == 401


def test_waiting_shape_and_warmup_bars(env):
    c, _ = env
    s = c.get("/v1/session", headers=AUTH).json()
    assert s["phase"] == "WAITING" and s["symbol"] == "NVDA" and s["mode"] == "REPLAY"
    for k in ("event_id", "as_of", "next_session", "deadline_utc"):
        assert s[k] is None
    r = c.get("/v1/bars?limit=1500", headers=AUTH).json()
    assert r["event_id"] is None and r["as_of"] is None
    assert len(r["bars"]) == 300
    assert set(r["bars"][0]) == {"date", "open", "high", "low", "close", "volume"}
    dates = [b["date"] for b in r["bars"]]
    assert dates == sorted(dates)


def test_advance_opens_event_with_deadline(env):
    c, _ = env
    s = advance(c)
    assert s["phase"] == "OPEN" and s["event_id"] == "evt-0001"
    assert s["deadline_utc"] == "2024-01-02T12:01:30Z"
    assert s["as_of"] and s["next_session"] and s["next_session"] > s["as_of"]
    assert advance(c)["event_id"] == "evt-0002"
    assert c.post("/_mock/close").json()["phase"] == "CLOSED"


def test_bars_limit_validation(env):
    c, _ = env
    assert c.get("/v1/bars?limit=0", headers=AUTH).status_code == 422
    r = c.get("/v1/bars?limit=1501", headers=AUTH)
    assert r.status_code == 422 and set(r.json()) == {"error_code", "message"}
    assert len(bars(c, 5)) == 5


def test_bars_never_exceed_as_of(env):
    c, _ = env
    s = advance(c)
    bs = bars(c)
    assert bs[-1]["date"] == s["as_of"]
    assert all(b["date"] <= s["as_of"] for b in bs)
    assert max(b["date"] for b in bs) < s["next_session"]


def test_next_session_skips_weekend(env):
    c, _ = env
    for _ in range(20):
        s = advance(c)
        if date.fromisoformat(s["as_of"]).weekday() == 4:
            nxt = date.fromisoformat(s["next_session"])
            assert nxt == date.fromisoformat(s["as_of"]) + timedelta(days=3)
            assert nxt.weekday() == 0
            return
    pytest.fail("no Friday event found")


def test_next_session_comes_from_bar_list():
    rows = [{"date": d, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100}
            for d in ("2024-01-02", "2024-01-03", "2024-01-09", "2024-01-10")]
    c, _ = make(bars=rows, warmup_rows=1)
    s = advance(c)
    assert (s["as_of"], s["next_session"]) == ("2024-01-03", "2024-01-09")


def test_finished_shape():
    rows = [{"date": f"2024-01-0{i}", "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0,
             "volume": 5} for i in range(1, 5)]
    c, _ = make(bars=rows, warmup_rows=3)
    assert advance(c)["phase"] == "OPEN"
    s = advance(c)
    assert s["phase"] == "FINISHED"
    assert s["as_of"] == "2024-01-04"
    assert s["event_id"] is None and s["next_session"] is None and s["deadline_utc"] is None
    assert s["evidence_deadline_utc"] == "2024-01-02T12:10:00Z"
    assert c.get("/v1/session", headers=AUTH).json()["phase"] == "FINISHED"


# ------------------------------------------------------------------ predictions


def test_prediction_201_then_identical_200_then_different_409(env):
    c, _ = env
    s = advance(c)
    p = pred(s)
    r1 = post_pred(c, p)
    assert r1.status_code == 201
    body = r1.json()
    assert len(body["receipt_id"]) == 32 and int(body["receipt_id"], 16) >= 0
    assert body["status"] == "ACCEPTED" and body["accepted_at"].endswith("Z")
    r2 = post_pred(c, copy.deepcopy(p))
    assert r2.status_code == 200 and r2.json() == body
    r3 = post_pred(c, pred(s, probability_up=0.7))
    assert r3.status_code == 409 and set(r3.json()) == {"error_code", "message"}


def test_wrong_roll_and_session_403(env):
    c, _ = env
    s = advance(c)
    assert post_pred(c, pred(s, roll_no="21I-9999")).status_code == 403
    assert post_pred(c, pred(s, session_id="other")).status_code == 403


@pytest.mark.parametrize("over", [
    {"status": "MISSED", "direction": None, "probability_up": None},
    {"probability_up": 1.2},
    {"probability_up": -0.1},
    {"direction": "DOWN"},
    {"probability_up": 0.5, "direction": "UP"},
    {"extra_key": 1},
    {"drift_detected": "no"},
    {"status": "ABSTAINED", "direction": None, "probability_up": None, "reason_code": "X"},
    {"status": "ABSTAINED", "direction": "UP", "probability_up": None,
     "reason_code": "INVALID_DATA"},
])
def test_prediction_invalid_422(env, over):
    c, _ = env
    s = advance(c)
    r = post_pred(c, pred(s, **over))
    assert r.status_code == 422 and set(r.json()) == {"error_code", "message"}


def test_prediction_missing_key_and_trained_through_future_422(env):
    c, _ = env
    s = advance(c)
    p = pred(s)
    del p["model_sha256"]
    assert post_pred(c, p).status_code == 422
    future = (date.fromisoformat(s["as_of"]) + timedelta(days=1)).isoformat()
    assert post_pred(c, pred(s, trained_through=future)).status_code == 422
    nan = c.post("/v1/predictions", content=b'{"probability_up": NaN}',
                 headers={**AUTH, "Content-Type": "application/json"})
    assert nan.status_code == 422


def test_tie_probability_is_down(env):
    c, _ = env
    s = advance(c)
    assert post_pred(c, pred(s, probability_up=0.5, direction="DOWN")).status_code == 201


def test_abstained_valid_path(env):
    c, _ = env
    s = advance(c)
    p = pred(s, status="ABSTAINED", direction=None, probability_up=None,
             reason_code="DRIFT_UNSAFE", drift_detected=True)
    assert post_pred(c, p).status_code == 201


def test_post_after_close_409_but_identical_retry_200(env):
    c, _ = env
    s = advance(c)
    accepted = pred(s)
    first = post_pred(c, accepted)
    assert first.status_code == 201
    c.post("/_mock/close")
    again = post_pred(c, accepted)
    assert again.status_code == 200 and again.json() == first.json()
    assert post_pred(c, pred(s, probability_up=0.9)).status_code == 409
    # A never-accepted payload for the same closed event is rejected.
    c2, _ = make()
    s2 = advance(c2)
    c2.post("/_mock/close")
    assert post_pred(c2, pred(s2)).status_code == 409


def test_stale_event_id_409(env):
    c, _ = env
    s1 = advance(c)
    advance(c)
    assert post_pred(c, pred(s1)).status_code == 409
    assert post_pred(c, pred(s1, event_id="evt-9999")).status_code == 409


def test_past_deadline_409_frozen_clock(env):
    c, clock = env
    s = advance(c)
    clock.now = T0 + timedelta(seconds=91)
    r = post_pred(c, pred(s))
    assert r.status_code == 409
    clock.now = T0 + timedelta(seconds=10)
    assert post_pred(c, pred(s)).status_code == 201


# ------------------------------------------------------------------ evidence


def test_evidence_201_200_409(env):
    c, _ = env
    s = advance(c)
    e = evid(s)
    r1 = c.post("/v1/agent-events", json=e, headers=AUTH)
    assert r1.status_code == 201 and len(r1.json()["receipt_id"]) == 32
    r2 = c.post("/v1/agent-events", json=e, headers=AUTH)
    assert r2.status_code == 200 and r2.json() == r1.json()
    r3 = c.post("/v1/agent-events", json=evid(s, outcome="changed"), headers=AUTH)
    assert r3.status_code == 409
    assert c.post("/v1/agent-events", json=evid(s, event_id=None, evidence_id="ev-2"),
                  headers=AUTH).status_code == 201


def test_evidence_413_422_403(env):
    c, _ = env
    s = advance(c)
    big = evid(s, details={"blob": "x" * 70000})
    assert c.post("/v1/agent-events", json=big, headers=AUTH).status_code == 413
    assert c.post("/v1/agent-events", json=evid(s, action="NOPE"), headers=AUTH).status_code == 422
    assert c.post("/v1/agent-events", json=evid(s, evidence_id=""), headers=AUTH).status_code == 422
    assert c.post("/v1/agent-events", json=evid(s, evidence_id="x" * 129),
                  headers=AUTH).status_code == 422
    assert c.post("/v1/agent-events", json=evid(s, details=[]), headers=AUTH).status_code == 422
    bad = evid(s)
    del bad["outcome"]
    assert c.post("/v1/agent-events", json=bad, headers=AUTH).status_code == 422
    r = c.post("/v1/agent-events", json=evid(s, roll_no="21I-1"), headers=AUTH)
    assert r.status_code == 403


def test_evidence_accepted_after_close_and_deadline_enforcement():
    c, clock = make()
    s = advance(c)
    c.post("/_mock/close")
    assert c.post("/v1/agent-events", json=evid(s), headers=AUTH).status_code == 201
    clock.now = T0 + timedelta(hours=1)  # not enforced by default
    assert c.post("/v1/agent-events", json=evid(s, evidence_id="late"),
                  headers=AUTH).status_code == 201

    c2, clock2 = make(enforce_evidence_deadline=True)
    s2 = advance(c2)
    c2.post("/_mock/close")
    clock2.now = T0 + timedelta(seconds=200)
    assert c2.post("/v1/agent-events", json=evid(s2), headers=AUTH).status_code == 201
    clock2.now = T0 + timedelta(hours=1)
    assert c2.post("/v1/agent-events", json=evid(s2, evidence_id="late"),
                   headers=AUTH).status_code == 409
    # identical retry of an accepted item still succeeds
    assert c2.post("/v1/agent-events", json=evid(s2), headers=AUTH).status_code == 200


# ------------------------------------------------------------------ faults / admin


def test_fault_injection_sequence_and_not_recorded(env):
    c, _ = env
    s = advance(c)
    c.post("/_mock/faults", json={"endpoint": "predictions", "sequence": [
        {"status": 503, "retry_after": 2}, {"status": 429, "retry_after": 1}]})
    p = pred(s)
    r1 = post_pred(c, p)
    assert r1.status_code == 503 and r1.headers["Retry-After"] == "2"
    r2 = post_pred(c, p)
    assert r2.status_code == 429 and r2.headers["Retry-After"] == "1"
    assert set(r2.json()) == {"error_code", "message"}
    got = c.get("/_mock/received").json()
    assert got["counts"]["predictions"] == 0 and got["counts"]["accepted_predictions"] == 0
    assert post_pred(c, p).status_code == 201
    got = c.get("/_mock/received").json()
    assert got["counts"]["accepted_predictions"] == 1
    assert got["predictions"][0]["status_code"] == 201


def test_timeout_fault_and_other_endpoints():
    c, _ = make(timeout_sleep_seconds=0.01)
    for ep, path in (("session", "/v1/session"), ("bars", "/v1/bars")):
        c.post("/_mock/faults", json={"endpoint": ep, "sequence": [{"status": "timeout"}]})
        assert c.get(path, headers=AUTH).status_code == 503
        assert c.get(path, headers=AUTH).status_code == 200
    s = advance(c)
    c.post("/_mock/faults", json={"endpoint": "agent-events",
                                  "sequence": [{"status": 500, "retry_after": None}]})
    r = c.post("/v1/agent-events", json=evid(s), headers=AUTH)
    assert r.status_code == 500 and "Retry-After" not in r.headers
    assert c.get("/_mock/received").json()["counts"]["evidence"] == 0


def test_received_records_rejections_and_reset(env):
    c, _ = env
    s = advance(c)
    post_pred(c, pred(s, probability_up=1.2))
    post_pred(c, pred(s))
    got = c.get("/_mock/received").json()
    assert [r["status_code"] for r in got["predictions"]] == [422, 201]
    assert c.post("/_mock/reset").json()["phase"] == "WAITING"
    assert c.get("/_mock/received").json()["counts"]["predictions"] == 0


# ------------------------------------------------------------------ scenarios


def clean_reference() -> list[dict[str, Any]]:
    c, _ = make()
    advance(c)
    return bars(c)


def test_scenario_snapshots_stable_across_repeat_gets(env):
    c, _ = env
    advance(c, "null_close")
    assert bars(c) == bars(c)


def test_null_close_only_latest():
    ref = clean_reference()
    c, _ = make()
    advance(c, "null_close")
    bs = bars(c)
    assert bs[-1]["close"] is None and bs[:-1] == ref[:-1]
    assert {k: v for k, v in bs[-1].items() if k != "close"} == {
        k: v for k, v in ref[-1].items() if k != "close"}


def test_duplicate_date_only_latest():
    ref = clean_reference()
    c, _ = make()
    advance(c, "duplicate_date")
    bs = bars(c)
    assert len(bs) == len(ref) + 1
    assert bs[-1] == bs[-2] and bs[:-1] == ref


def test_negative_volume_only_latest():
    ref = clean_reference()
    c, _ = make()
    advance(c, "negative_volume")
    bs = bars(c)
    assert bs[-1]["volume"] < 0 and bs[:-1] == ref[:-1]
    assert {k: v for k, v in bs[-1].items() if k != "volume"} == {
        k: v for k, v in ref[-1].items() if k != "volume"}


def test_bad_ohlc_only_latest():
    ref = clean_reference()
    c, _ = make()
    advance(c, "bad_ohlc")
    bs = bars(c)
    assert bs[-1]["high"] < bs[-1]["low"] and bs[:-1] == ref[:-1]


def test_malformed_defect_does_not_persist_to_next_event():
    c, _ = make()
    advance(c, "null_close")
    advance(c)
    assert all(b["close"] is not None for b in bars(c))


def test_repair_previous_changes_earlier_bar():
    c, _ = make()
    s1 = advance(c)
    before = {b["date"]: b for b in bars(c)}
    s2 = advance(c, "repair_previous")
    after = {b["date"]: b for b in bars(c)}
    changed = [d for d in before if before[d] != after[d]]
    assert changed, "an earlier bar must have been corrected"
    assert all(d <= s1["as_of"] for d in changed)
    assert after[s2["as_of"]]["date"] == s2["as_of"]
    for b in after.values():
        assert b["high"] >= max(b["open"], b["close"]) and b["low"] <= min(b["open"], b["close"])


def _valid(b: dict[str, Any]) -> bool:
    return (b["low"] <= min(b["open"], b["close"]) and b["high"] >= max(b["open"], b["close"])
            and b["low"] > 0 and b["volume"] >= 0)


def _abs_returns(bs: list[dict[str, Any]]) -> list[float]:
    return [abs(bs[i]["close"] / bs[i - 1]["close"] - 1) for i in range(1, len(bs))]


def _run_shift(scenario: str, extra_events: int = 6) -> tuple[list[dict], list[dict]]:
    ref_c, _ = make()
    c, _ = make()
    advance(ref_c)
    advance(c, scenario)
    for _ in range(extra_events):
        advance(ref_c)
        advance(c)
    return bars(ref_c), bars(c)


def test_vol_shift_amplifies_later_bars_and_keeps_ohlc_valid():
    ref, shifted = _run_shift("vol_shift:3")
    n = 7
    assert ref[:-n] == shifted[:-n]
    assert all(_valid(b) for b in shifted)
    r_ref = sum(_abs_returns(ref[-n - 1:])) / n
    r_new = sum(_abs_returns(shifted[-n - 1:])) / n
    assert r_new > 2 * r_ref


def test_return_shift_adds_daily_drift_and_keeps_ohlc_valid():
    ref, shifted = _run_shift("return_shift:0.01")
    n = 7
    assert ref[:-n] == shifted[:-n]
    assert all(_valid(b) for b in shifted)
    for i in range(len(shifted) - n, len(shifted)):
        r_new = shifted[i]["close"] / shifted[i - 1]["close"] - 1
        r_old = ref[i]["close"] / ref[i - 1]["close"] - 1
        assert r_new - r_old == pytest.approx(0.01, abs=0.002)
    assert shifted[-1]["close"] > ref[-1]["close"]


def test_volume_shift_multiplies_later_volume():
    ref, shifted = _run_shift("volume_shift:2")
    n = 7
    assert ref[:-n] == shifted[:-n]
    assert all(_valid(b) for b in shifted)
    for a, b in zip(ref[-n:], shifted[-n:], strict=True):
        assert b["volume"] == 2 * a["volume"]
        assert b["close"] == a["close"]


def test_unknown_scenario_422(env):
    c, _ = env
    assert c.post("/_mock/advance", json={"scenario": "bogus"}).status_code == 422
    assert c.post("/_mock/advance", json={"scenario": "vol_shift:abc"}).status_code == 422
