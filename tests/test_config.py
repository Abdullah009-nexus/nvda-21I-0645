"""Settings: mode rules, credentials, and frozen thresholds."""
import pytest

from nvda import policy
from nvda.config import ConfigError, Settings
from nvda.metrics import Metrics


def make(**kw):
    return Settings(_env_file=None, **kw)


def test_offline_starts_without_any_credentials():
    s = make(data_mode="offline")
    s.validate_for_mode()
    assert not s.is_replay and s.roll_no == "21I-0645"


def test_replay_without_credentials_fails_clearly_and_names_what_is_missing():
    with pytest.raises(ConfigError) as err:
        make(data_mode="replay").validate_for_mode()
    for name in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        assert name in str(err.value)


def test_replay_rejects_a_base_url_that_includes_v1():
    s = make(data_mode="replay", market_api_url="https://x.example/v1",
             market_api_token="t", session_id="s")
    with pytest.raises(ConfigError):
        s.validate_for_mode()


def test_bad_values_are_refused_and_the_token_is_not_in_the_repr():
    for bad in ({"data_mode": "live"}, {"bars_limit": 0}, {"bars_limit": 1501},
                {"poll_seconds": 0}):
        with pytest.raises(ValueError):
            make(**bad)
    assert "s3cret" not in repr(make(market_api_token="s3cret"))


def test_environment_cannot_override_frozen_thresholds(monkeypatch):
    monkeypatch.setenv("DRIFT_KS_ALPHA", "0.5")
    monkeypatch.setenv("GATE_MIN_ROWS", "1")
    monkeypatch.setenv("DRIFT_CONFIRM_EVENTS", "1")
    s = make()
    assert not hasattr(s, "drift_ks_alpha") and not hasattr(s, "gate_min_rows")
    assert policy.DRIFT_KS_ALPHA == 1e-3 and policy.GATE_MIN_ROWS == 250
    assert policy.DRIFT_CONFIRM_EVENTS == 2


def test_required_metrics_exist_before_the_first_event():
    text = Metrics().render().decode()
    for name in ("nvda_predictions_total", "nvda_data_validation_failures_total",
                 "nvda_drift_detected", "nvda_model_retrains_total",
                 "nvda_prediction_latency_seconds", "nvda_submission_failures_total"):
        assert name in text
    assert 'nvda_predictions_total{status="ABSTAINED"} 0.0' in text
    assert 'nvda_model_retrains_total{outcome="failed"} 0.0' in text
