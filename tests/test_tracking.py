import json

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

from nvda import features, model, tracking


@pytest.fixture(scope="module")
def report():
    rng = np.random.default_rng(3)
    n = 700
    ret = np.zeros(n)
    for t in range(1, n):
        ret[t] = 0.5 * ret[t - 1] + rng.normal(0, 0.015)
    close = 100 * np.exp(np.cumsum(ret))
    frame = pd.DataFrame(
        {"date": pd.bdate_range("2016-01-01", periods=n), "open": close, "high": close * 1.001,
         "low": close * 0.999, "close": close, "volume": rng.integers(1_000_000, 2_000_000, n)}
    )
    return model.fit_pipeline(features.training_frame(frame))


DATA_INFO = {"tag": "data-test", "rows": 700, "canonical_sha256": "ab" * 32}


def test_run_is_logged_with_params_metrics_tags_and_artifacts(report, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id, error = tracking.log_training_run(
        report, DATA_INFO, run_name="unit", tracking_uri=uri, experiment="unit-test"
    )
    assert error is None and run_id

    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(run_id)
    assert run.data.params["selected_model"] == report.selected
    assert float(run.data.params["blend_weight"]) == report.weight
    assert run.data.tags["data.tag"] == "data-test"
    assert run.data.tags["data.canonical_sha256"] == "ab" * 32
    assert "git_commit" in run.data.tags
    assert run.data.metrics["oof_baseline_brier"] > 0
    assert "oof_blend_brier_gain_vs_baseline" in run.data.metrics

    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}
    assert {"model.joblib", "summary.json"} <= artifacts


def test_logged_model_artifact_reloads_and_predicts(report, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id, _ = tracking.log_training_run(
        report, DATA_INFO, run_name="reload", tracking_uri=uri, experiment="unit-test"
    )
    mlflow.set_tracking_uri(uri)
    local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model.joblib")
    reloaded = joblib.load(local)
    assert reloaded.name == report.model.name
    row = pd.DataFrame([[0.0] * len(reloaded.feature_names)], columns=reloaded.feature_names)
    assert 0.0 <= reloaded.predict_up(row, 0.5) <= 1.0


def test_summary_artifact_is_valid_json(report, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id, _ = tracking.log_training_run(
        report, DATA_INFO, run_name="summary", tracking_uri=uri, experiment="unit-test"
    )
    mlflow.set_tracking_uri(uri)
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="summary.json")
    summary = json.loads(open(path, encoding="utf-8").read())
    assert summary["selected"] == report.selected
    assert summary["data"]["tag"] == "data-test"


def test_tracking_failure_is_reported_and_never_raises(report):
    run_id, error = tracking.log_training_run(
        report, DATA_INFO, run_name="bad", tracking_uri="http://127.0.0.1:1/",
        experiment="unit-test",
    )
    assert run_id is None
    assert error
