"""Agent against the in-process contract mock: decisions, retries, restart, drift and retrain."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mock.market_mock import MockConfig, create_app
from nvda import policy
from nvda.agent import BASELINE_VERSION, Agent
from nvda.client import MarketClient
from nvda.config import Settings
from nvda.registry import Registry
from nvda.store import ACCEPTED, Store
from test_drift import synthetic_bars
from test_promotion import fast_fit, inverted_fit

DEAD_TRACKING = "http://127.0.0.1:1/"
WARMUP = 500
# trained once per test session: the data and the first model are identical for every test
_TRAINED_MODELS = Path(tempfile.mkdtemp(prefix="nvda-e2e-")) / "models"


class MockTransport:
    """Lets MarketClient talk to the FastAPI mock without sockets."""

    def __init__(self, tc: TestClient):
        self.tc = tc

    def request(self, method, url, *, headers, data, params, timeout):
        return self.tc.request(method, url.replace("http://mock", ""), headers=headers,
                               content=data, params=params)


class Env:
    def __init__(self, tmp_path, retrain_fit=None, n_bars=640, retrain_sync=True):
        self.tmp = tmp_path
        self.bars = synthetic_bars(n_bars)
        csv = tmp_path / "nvda.csv"
        pd.DataFrame(self.bars[:WARMUP]).to_csv(csv, index=False)
        self.tc = TestClient(create_app(MockConfig(bars=self.bars, warmup_rows=WARMUP)))
        self.settings = Settings(
            _env_file=None, roll_no="21I-0645", data_mode="replay", market_api_url="http://mock",
            market_api_token="test-token", session_id="mock-session",
            dataset_path=str(csv), evidence_path=str(tmp_path / "evidence"),
            models_path=str(tmp_path / "models"), mlflow_tracking_uri=DEAD_TRACKING)
        self.fit_fn, self.retrain_sync = fast_fit, retrain_sync
        self.agent = self.new_agent()
        if _TRAINED_MODELS.exists():  # every test starts from the same trained model
            shutil.copytree(_TRAINED_MODELS, self.settings.models_path, dirs_exist_ok=True)
        self.agent.bootstrap()  # the first model is always a normal one
        if not _TRAINED_MODELS.exists():
            shutil.copytree(self.settings.models_path, _TRAINED_MODELS)
        if retrain_fit is not None:
            self.fit_fn = self.agent.fit_fn = retrain_fit  # later retrains use this fit

    def new_agent(self) -> Agent:
        client = MarketClient("http://mock", "test-token", transport=MockTransport(self.tc),
                              sleep=lambda s: None)
        return Agent(self.settings, store=Store(self.settings.evidence_path),
                     registry=Registry(self.settings.models_path), client=client,
                     fit_fn=self.fit_fn, retrain_sync=self.retrain_sync)

    def advance(self, scenario=None, ticks=1):
        r = self.tc.post("/_mock/advance", json={"scenario": scenario})
        assert r.status_code == 200, r.text
        for _ in range(ticks):
            self.agent.tick()

    def received(self):
        return self.tc.get("/_mock/received").json()

    def actions(self):
        lines = self.agent.store.events_log.read_text(encoding="utf-8").splitlines()
        return [json.loads(x) for x in lines]


def test_clean_event_is_predicted_accepted_and_never_decided_twice(tmp_path):
    env = Env(tmp_path)
    env.agent.tick()  # WAITING: warm-up bars
    env.advance(ticks=3)  # extra ticks on the same event
    got = env.received()["predictions"]
    assert [p["status_code"] for p in got] == [201]
    body = got[0]["payload"]
    assert body["status"] == "PREDICTED" and body["probability_up"] is not None
    assert body["model_version"] == "nvda-v1" and body["trained_through"] <= body["as_of"]
    row = env.agent.store.get_decision("mock-session", body["event_id"])
    assert row["status"] == ACCEPTED and row["receipt"]["receipt_id"]
    assert env.agent.status()["last_receipt_id"] == row["receipt"]["receipt_id"]
    actions = [e["action"] for e in env.actions()]
    assert {"FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"} <= set(actions)
    assert env.agent.store.evidence_counts("mock-session")  # evidence queued, not yet sent


def test_malformed_latest_bar_abstains_with_invalid_data(tmp_path):
    env = Env(tmp_path)
    env.agent.tick()
    env.advance("null_close")
    sent = env.received()["predictions"][0]["payload"]
    assert sent["status"] == "ABSTAINED" and sent["reason_code"] == "INVALID_DATA"
    assert sent["direction"] is None and sent["probability_up"] is None
    assert env.agent.metrics.validation_failures._value.get() >= 1


def test_transient_503_is_retried_with_the_same_payload_and_logged(tmp_path):
    env = Env(tmp_path)
    env.agent.tick()
    env.tc.post("/_mock/faults", json={"endpoint": "predictions",
                                       "sequence": [{"status": 503, "retry_after": 0}]})
    env.advance()
    assert [p["status_code"] for p in env.received()["predictions"]] == [201]
    lines = env.agent.store.predictions_log.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines]
    assert [r["http_status"] for r in rows] == [503, 201]
    assert rows[0]["payload"] == rows[1]["payload"]


def test_restart_does_not_decide_an_accepted_event_again(tmp_path):
    env = Env(tmp_path)
    env.agent.tick()
    env.advance()
    env.agent.store.close()
    restarted = env.new_agent()
    restarted.bootstrap()
    restarted.tick()
    assert len(env.received()["predictions"]) == 1
    assert restarted.store.latest_decision("mock-session")["status"] == ACCEPTED


def test_evidence_is_delivered_after_the_prediction(tmp_path):
    env = Env(tmp_path)
    env.agent.tick()
    env.advance()
    assert env.received()["evidence"] == []  # prediction first, evidence later
    assert env.agent.flush_evidence() > 0
    sent = [e["payload"]["action"] for e in env.received()["evidence"]]
    assert "DRIFT_CHECK" in sent
    assert env.agent.store.receipts_log.exists()


def test_retrain_guard_blocks_until_there_is_enough_evidence(tmp_path):
    env = Env(tmp_path)
    env.agent.tick()
    env.advance()
    agent = env.agent
    agent.tracker.active = True  # an episode is open
    agent.pending_retrain = True
    agent.change_as_of = "2999-01-01"  # no matured forecast after this point
    history = agent.store.history()
    agent._maybe_retrain("evt-x", history[-1]["date"], history, type("R", (), {"reasons": []})(),
                         type("O", (), {"actionable": False})())
    blocked = [e for e in env.actions() if e["action"] == "RETRAIN_REQUESTED"]
    assert blocked and blocked[-1]["outcome"] == "BLOCKED"
    assert agent.metrics.retrain_blocked._value.get() >= 1 and agent.pending_retrain


def _drive_shift(env: Env, events_before=25, events_after=45):
    env.agent.tick()
    for _ in range(events_before):
        env.advance()
    env.advance("vol_shift:6")
    for _ in range(events_after - 1):
        env.advance()


def test_drift_triggers_retrain_and_a_candidate_is_judged_by_the_gate(tmp_path):
    env = Env(tmp_path, n_bars=WARMUP + 80)
    _drive_shift(env)
    seq = [(e["action"], e["outcome"]) for e in env.actions()]
    assert ("DRIFT_CHECK", "DETECTED") in seq
    assert any(a == "RETRAIN_REQUESTED" and o == "STARTED" for a, o in seq)
    assert ("TRAIN", "DONE") in seq and any(a == "QUALITY_CHECK" for a, _ in seq)
    assert any(a in ("PROMOTE", "REJECT") for a, _ in seq)
    retrains = env.agent.metrics.retrains
    assert sum(retrains.labels(o)._value.get() for o in ("promoted", "rejected")) >= 1


def test_rejected_candidate_keeps_safe_mode_and_serves_the_baseline(tmp_path):
    env = Env(tmp_path, retrain_fit=inverted_fit, n_bars=WARMUP + 80)  # bad candidates only
    _drive_shift(env)
    seq = [(e["action"], e["outcome"]) for e in env.actions()]
    assert ("REJECT", "REJECTED") in seq and ("PROMOTE", "PROMOTED") not in seq
    assert env.agent.model_version == "nvda-v1"  # the incumbent keeps serving
    assert env.agent.safe_mode  # and drift protection stays on
    safe = [e for e in env.actions() if e["action"] == "PREDICT"
            and e["outcome"] == "BASELINE_SAFE_MODE"]
    assert safe and all(e["details"]["probability_up"] == e["details"]["baseline_p"]
                        for e in safe)
    assert BASELINE_VERSION == "nvda-baseline" and policy.DRIFT_CONFIRM_EVENTS == 2

