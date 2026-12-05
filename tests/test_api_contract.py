"""The five required endpoints on the student host."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nvda.agent import Agent
from nvda.api import build_agent, create_app
from nvda.config import ConfigError, Settings
from nvda.registry import Registry
from nvda.store import Store
from test_drift import synthetic_bars
from test_promotion import fast_fit


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    csv = root / "nvda.csv"
    pd.DataFrame(synthetic_bars(500)).to_csv(csv, index=False)
    settings = Settings(_env_file=None, dataset_path=str(csv), evidence_path=str(root / "ev"),
                        models_path=str(root / "models"),
                        mlflow_tracking_uri="http://127.0.0.1:1/")
    agent = Agent(settings, store=Store(settings.evidence_path),
                  registry=Registry(settings.models_path), fit_fn=fast_fit)
    return settings, agent


def test_before_a_model_is_loaded_ready_is_503_and_the_rest_still_work(trained):
    settings, agent = trained
    client = TestClient(create_app(settings, agent, autostart=False))
    assert client.get("/health").json() == {"status": "ok", "roll_no": "21I-0645"}
    r = client.get("/ready")
    assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
    assert client.get("/prediction/latest").status_code == 404
    status = client.get("/agent/status").json()
    assert {"roll_no", "last_event_id", "state", "last_action", "model_version",
            "drift_detected", "last_receipt_id"} <= set(status)
    assert status["last_event_id"] is None and status["last_receipt_id"] is None
    text = client.get("/metrics").text
    assert "nvda_predictions_total" in text and "nvda_drift_detected 0.0" in text


def test_ready_becomes_200_with_the_version_once_the_model_loads(trained):
    settings, agent = trained
    agent.bootstrap()
    client = TestClient(create_app(settings, agent, autostart=False))
    r = client.get("/ready")
    assert r.status_code == 200 and r.json() == {"ready": True, "model_version": "nvda-v1"}
    assert 'nvda_model_info{version="nvda-v1"} 1.0' in client.get("/metrics").text
    assert client.get("/agent/status").json()["state"] == "OFFLINE"


def test_prediction_latest_returns_the_last_attempted_envelope(trained):
    settings, agent = trained
    envelope = {"schema_version": "1.0", "event_id": "evt-9", "status": "PREDICTED"}
    agent.store.save_pending(agent.session_id, "evt-9", envelope)
    client = TestClient(create_app(settings, agent, autostart=False))
    assert client.get("/prediction/latest").json() == envelope


def test_replay_without_credentials_stops_at_start_up_with_a_clear_error():
    with pytest.raises(ConfigError, match="MARKET_API_TOKEN"):
        build_agent(Settings(_env_file=None, data_mode="replay"))


def test_episode_state_and_unhashable_snapshots_are_handled(tmp_path):
    settings = Settings(_env_file=None, evidence_path=str(tmp_path / "ev"),
                        models_path=str(tmp_path / "m"))
    first = Agent(settings, store=Store(settings.evidence_path), registry=Registry(tmp_path / "m"))
    first.tracker.active = True
    first.pending_retrain = True
    first.change_as_of = "2026-01-02"
    first._save_state()
    second = Agent(settings, store=Store(settings.evidence_path), registry=Registry(tmp_path / "m"))
    assert second.tracker.active and second.pending_retrain and second.safe_mode
    assert second.change_as_of == "2026-01-02"
    assert second._data_sha([{"close": 1.0}]) is None  # a row without a date: no hash, no crash
    assert second._data_sha(["junk"]) is None


def test_status_after_a_restart_still_shows_the_last_event_and_receipt(tmp_path):
    settings = Settings(_env_file=None, evidence_path=str(tmp_path / "ev"),
                        models_path=str(tmp_path / "m"))
    store = Store(settings.evidence_path)
    store.save_pending(settings.session_id or "offline", "evt-5", {"event_id": "evt-5"})
    store.mark_accepted(settings.session_id or "offline", "evt-5", {"receipt_id": "r" * 32})
    store.log_event(roll_no="21I-0645", session_id="offline", event_id="evt-5", action="SUBMIT",
                    outcome="ACCEPTED", model_version=None, details={})
    store.close()
    reborn = Agent(settings, store=Store(settings.evidence_path),
                   registry=Registry(tmp_path / "m"))
    status = reborn.status()
    assert status["last_event_id"] == "evt-5" and status["last_receipt_id"] == "r" * 32
    assert status["last_action"] == "SUBMIT"
