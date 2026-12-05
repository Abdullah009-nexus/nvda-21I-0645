"""Test speed policy: the default run skips the heavy retraining scenarios.

Run everything with:  pytest -m "slow or not slow"   (or only the heavy ones: pytest -m slow)
"""
import pytest

# one cheap lifecycle test per behaviour stays in the default run
KEEP_FAST = {"test_first_good_candidate_is_promoted_even_when_mlflow_is_down",
             "test_promoted_manifest_carries_a_calibrated_drift_reference"}


def pytest_collection_modifyitems(items):
    for item in items:
        module = item.module.__name__
        if module == "test_promotion" and "train" in item.fixturenames \
                and item.name not in KEEP_FAST:
            item.add_marker(pytest.mark.slow)
        if module == "test_agent_e2e" and item.name in {
                "test_drift_triggers_retrain_and_a_candidate_is_judged_by_the_gate",
                "test_rejected_candidate_keeps_safe_mode_and_serves_the_baseline"}:
            item.add_marker(pytest.mark.slow)
