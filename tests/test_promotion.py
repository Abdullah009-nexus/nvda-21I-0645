import json

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from nvda import data, features, lifecycle, model, policy
from nvda.gate import evaluate_gate
from nvda.registry import MODEL_FILE, Registry

DEAD_TRACKING = "http://127.0.0.1:1/"  # MLflow unreachable: promotion must still work


def _series(n=1000, phi=0.6, seed=1):
    rng = np.random.default_rng(seed)
    ret = np.zeros(n)
    for t in range(1, n):
        ret[t] = phi * ret[t - 1] + rng.normal(0, 0.015)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {"date": pd.bdate_range("2015-01-01", periods=n), "open": open_,
         "high": np.maximum(open_, close) * 1.002, "low": np.minimum(open_, close) * 0.998,
         "close": close, "volume": rng.integers(1_000_000, 3_000_000, n)}
    )


@pytest.fixture(scope="module")
def train():
    return features.training_frame(_series())


DATA_INFO = {"tag": "data-test", "rows": 1000, "canonical_sha256": "cd" * 32}


class InvertedEstimator:
    """Module-level so it can be pickled: predicts the opposite direction."""

    def __init__(self, inner):
        self.inner = inner

    def predict_proba(self, X):
        return self.inner.predict_proba(X)[:, ::-1]


def fast_fit(train_frame):
    return model.fit_pipeline(train_frame, n_splits=2)  # fewer folds keeps tests quick


def inverted_fit(train_frame):
    report = fast_fit(train_frame)
    report.model.estimator = InvertedEstimator(report.model.estimator)
    report.model.weight = 1.0
    return report


# ------------------------------------------------------------------ gate unit tests
Y = np.array([1, 0] * 60)
BASE = np.full(120, 0.5)  # Brier 0.25
GOOD = np.where(Y == 1, 0.6, 0.4)  # Brier 0.16


def _gate(**overrides):
    args = dict(n_train_rows=1000, trained_through="2017-01-03", as_of="2017-01-03",
                y_holdout=Y, candidate_p=GOOD, baseline_p=BASE, incumbent_p=None)
    args.update(overrides)
    return evaluate_gate(**args)


def test_gate_passes_a_good_candidate_without_an_incumbent():
    result = _gate()
    assert result.passed and result.failed_checks == []
    assert result.metrics["candidate_brier"] == pytest.approx(0.16)


def test_gate_fails_on_too_few_rows():
    assert _gate(n_train_rows=policy.GATE_MIN_ROWS - 1).failed_checks == ["min_rows"]
    assert _gate(n_train_rows=policy.GATE_MIN_ROWS).passed


def test_gate_fails_when_training_cutoff_is_after_as_of():
    assert _gate(trained_through="2017-01-04").failed_checks == ["cutoff_not_after_as_of"]
    assert _gate(trained_through=None).failed_checks == ["cutoff_not_after_as_of"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1.2, -0.1])
def test_gate_fails_on_invalid_probabilities(bad):
    cand = GOOD.copy()
    cand[3] = bad
    result = _gate(candidate_p=cand)
    assert not result.passed
    assert "probabilities_valid" in result.failed_checks


def test_gate_fails_a_candidate_worse_than_the_baseline():
    result = _gate(candidate_p=np.where(Y == 1, 0.4, 0.6))
    assert result.failed_checks == ["not_worse_than_baseline"]


def test_gate_baseline_margin_boundary():
    q_ok = 0.5 + np.sqrt(policy.GATE_BASELINE_MARGIN) - 1e-4
    q_bad = 0.5 + np.sqrt(policy.GATE_BASELINE_MARGIN) + 1e-3
    assert _gate(candidate_p=np.full(120, q_ok)).passed
    assert _gate(candidate_p=np.full(120, q_bad)).failed_checks == ["not_worse_than_baseline"]


def test_gate_fails_a_candidate_worse_than_the_incumbent():
    result = _gate(candidate_p=BASE, incumbent_p=GOOD)
    assert result.failed_checks == ["not_worse_than_incumbent"]


def test_gate_incumbent_tolerance_boundary():
    # Incumbent Brier is 0.16, so the limit is 0.16 * 1.02 = 0.1632.
    # Shifting every forecast d toward 0.5 gives Brier (0.4 + d) ** 2:
    # d = 0.003 -> 0.1624 (inside the limit), d = 0.01 -> 0.1681 (outside).
    inside = np.where(Y == 1, 0.6 - 0.003, 0.4 + 0.003)
    outside = np.where(Y == 1, 0.6 - 0.01, 0.4 + 0.01)
    assert _gate(candidate_p=inside, incumbent_p=GOOD).passed
    assert _gate(candidate_p=outside, incumbent_p=GOOD).failed_checks == [
        "not_worse_than_incumbent"
    ]


def test_incumbent_is_judged_only_on_rows_it_never_saw():
    # Candidate is terrible on the first 60 rows (which the incumbent was fitted on) and
    # matches the incumbent on the 60 unseen rows, so the incumbent check must pass.
    seen = np.arange(120) < 60
    candidate = np.where(seen, np.where(Y == 1, 0.4, 0.6), GOOD)
    result = _gate(candidate_p=candidate, incumbent_p=GOOD, incumbent_unseen=~seen)
    assert "not_worse_than_incumbent" not in result.failed_checks
    assert result.metrics["incumbent_unseen_rows"] == 60


def test_incumbent_check_fails_when_worse_on_the_unseen_rows():
    seen = np.arange(120) < 60
    candidate = np.where(seen, GOOD, BASE)
    result = _gate(candidate_p=candidate, incumbent_p=GOOD, incumbent_unseen=~seen)
    assert result.failed_checks == ["not_worse_than_incumbent"]


def test_too_few_unseen_rows_means_the_incumbent_check_has_no_evidence():
    few = np.arange(120) >= 120 - (policy.GATE_MIN_INCUMBENT_ROWS - 1)
    result = _gate(candidate_p=BASE, incumbent_p=GOOD, incumbent_unseen=few)
    assert result.passed  # baseline check still applies and BASE is not worse than baseline
    enough = np.arange(120) >= 120 - policy.GATE_MIN_INCUMBENT_ROWS
    result = _gate(candidate_p=BASE, incumbent_p=GOOD, incumbent_unseen=enough)
    assert result.failed_checks == ["not_worse_than_incumbent"]


def test_too_few_unseen_rows_never_rescues_a_candidate_worse_than_baseline():
    few = np.zeros(120, dtype=bool)
    bad = np.where(Y == 1, 0.4, 0.6)
    result = _gate(candidate_p=bad, incumbent_p=GOOD, incumbent_unseen=few)
    assert result.failed_checks == ["not_worse_than_baseline"]


# --------------------------------------------------------------------- registry tests
def _tiny(name="tiny"):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(int)
    est = LogisticRegression().fit(X, y)
    return model.ServingModel(name, est, 0.5, ["a", "b"])


def _row():
    return pd.DataFrame({"a": [0.5], "b": [0.1]})


def test_register_stores_model_and_manifest_with_matching_hash(tmp_path):
    reg = Registry(tmp_path)
    stored = reg.register("nvda-v1", _tiny(), {"trained_through": "2017-01-03"})
    from nvda.data import sha256_file

    assert stored["model_sha256"] == sha256_file(tmp_path / "nvda-v1" / MODEL_FILE)
    assert reg.manifest("nvda-v1")["trained_through"] == "2017-01-03"
    assert reg.versions() == ["nvda-v1"]
    assert reg.load_current() is None  # registered is not serving


def test_register_refuses_to_overwrite_a_version(tmp_path):
    reg = Registry(tmp_path)
    reg.register("nvda-v1", _tiny(), {})
    with pytest.raises(FileExistsError):
        reg.register("nvda-v1", _tiny(), {})


def test_promote_requires_a_registered_version(tmp_path):
    with pytest.raises(FileNotFoundError):
        Registry(tmp_path).promote("nvda-v9")


def test_promote_switches_the_pointer_and_keeps_the_previous_version(tmp_path):
    reg = Registry(tmp_path)
    reg.register("nvda-v1", _tiny("one"), {})
    reg.register("nvda-v2", _tiny("two"), {})
    reg.promote("nvda-v1")
    reg.promote("nvda-v2", {"note": "x"})
    pointer = reg.current_pointer()
    assert pointer["version"] == "nvda-v2" and pointer["previous"] == "nvda-v1"
    assert reg.load_current().model.name == "two"
    assert [e["action"] for e in reg.audit_entries()] == ["PROMOTE", "PROMOTE"]
    assert not list(tmp_path.glob("*.tmp"))


def test_next_version_counts_rejected_candidates(tmp_path):
    reg = Registry(tmp_path)
    assert reg.next_version() == "nvda-v1"
    reg.register("nvda-v1", _tiny(), {})
    reg.record_rejection("nvda-v2", {"failed_checks": ["x"]})
    assert reg.next_version() == "nvda-v3"


def test_corrupt_current_model_falls_back_to_the_previous_version(tmp_path):
    reg = Registry(tmp_path)
    reg.register("nvda-v1", _tiny("one"), {})
    reg.register("nvda-v2", _tiny("two"), {})
    reg.promote("nvda-v1")
    reg.promote("nvda-v2")
    (tmp_path / "nvda-v2" / MODEL_FILE).write_bytes(b"not a model")
    loaded = reg.load_current()
    assert loaded.version == "nvda-v1" and loaded.fell_back
    assert 0.0 <= loaded.model.predict_up(_row(), 0.5) <= 1.0


def test_deleted_current_model_falls_back(tmp_path):
    reg = Registry(tmp_path)
    reg.register("nvda-v1", _tiny("one"), {})
    reg.register("nvda-v2", _tiny("two"), {})
    reg.promote("nvda-v1")
    reg.promote("nvda-v2")
    (tmp_path / "nvda-v2" / MODEL_FILE).unlink()
    assert reg.load_current().version == "nvda-v1"


def test_corrupt_model_without_a_previous_version_is_unavailable(tmp_path):
    reg = Registry(tmp_path)
    reg.register("nvda-v1", _tiny(), {})
    reg.promote("nvda-v1")
    (tmp_path / "nvda-v1" / MODEL_FILE).write_bytes(b"junk")
    assert reg.load_current() is None


def test_a_valid_pickle_with_the_wrong_hash_is_not_loaded(tmp_path):
    reg = Registry(tmp_path)
    reg.register("nvda-v1", _tiny("one"), {})
    reg.register("nvda-v2", _tiny("two"), {})
    reg.promote("nvda-v2")
    import joblib

    joblib.dump(_tiny("swapped"), tmp_path / "nvda-v2" / MODEL_FILE)
    assert reg.load("nvda-v2") is None


def test_export_manifest_copies_the_version_manifest(tmp_path):
    reg = Registry(tmp_path / "models")
    reg.register("nvda-v1", _tiny(), {"trained_through": "2017-01-03"})
    out = tmp_path / "evidence" / "model_manifest.json"
    reg.export_manifest("nvda-v1", out)
    assert json.loads(out.read_text())["version"] == "nvda-v1"


# ------------------------------------------------------------------- lifecycle tests
def _as_of(train_frame):
    return train_frame.trained_through


def test_first_good_candidate_is_promoted_even_when_mlflow_is_down(train, tmp_path):
    reg = Registry(tmp_path)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO,
                                 as_of=_as_of(train), tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    assert out.decision == lifecycle.PROMOTED and out.candidate_version == "nvda-v1"
    assert out.mlflow_run_id is None and out.mlflow_error
    assert reg.current_pointer()["version"] == "nvda-v1"
    manifest = reg.manifest("nvda-v1")
    assert manifest["trained_through"] <= _as_of(train)
    assert manifest["gate"]["passed"] is True
    assert manifest["data"]["canonical_sha256"] == "cd" * 32
    assert reg.audit_entries()[0]["action"] == "PROMOTE"


def test_second_good_candidate_replaces_the_first_and_keeps_it_as_fallback(train, tmp_path):
    reg = Registry(tmp_path)
    lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                           tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                                 tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    assert out.promoted and out.candidate_version == "nvda-v2"
    pointer = reg.current_pointer()
    assert pointer["version"] == "nvda-v2" and pointer["previous"] == "nvda-v1"


def test_a_bad_candidate_is_rejected_and_the_incumbent_keeps_serving(train, tmp_path):
    reg = Registry(tmp_path)
    lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                           tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    before = reg.current_pointer()
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                                 tracking_uri=DEAD_TRACKING, fit_fn=inverted_fit)
    assert out.decision == lifecycle.REJECTED
    assert "not_worse_than_baseline" in out.gate.failed_checks
    assert out.serving_version == "nvda-v1"
    assert reg.current_pointer() == before
    assert reg.versions() == ["nvda-v1"]  # the rejected candidate was never registered
    last = reg.audit_entries()[-1]
    assert last["action"] == "REJECT" and last["candidate_version"] == "nvda-v2"
    assert reg.load_current().version == "nvda-v1"


def test_retraining_on_newer_data_is_compared_with_an_incumbent_on_unseen_rows(train, tmp_path):
    reg = Registry(tmp_path)
    older = train.iloc(0, 700)
    lifecycle.run_training(older, registry=reg, data_info=DATA_INFO, as_of=_as_of(older),
                           tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                                 tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    # The incumbent never saw the newest 120 rows, so a real comparison happens.
    assert out.gate.metrics["incumbent_unseen_rows"] == policy.HOLDOUT_ROWS
    assert out.gate.metrics["incumbent_brier"] is not None
    assert out.promoted
    assert reg.current_pointer()["previous"] == "nvda-v1"


def test_a_bad_retrain_loses_to_the_incumbent_on_unseen_rows(train, tmp_path):
    reg = Registry(tmp_path)
    older = train.iloc(0, 700)
    lifecycle.run_training(older, registry=reg, data_info=DATA_INFO, as_of=_as_of(older),
                           tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                                 tracking_uri=DEAD_TRACKING, fit_fn=inverted_fit)
    assert out.decision == lifecycle.REJECTED
    assert "not_worse_than_baseline" in out.gate.failed_checks
    assert "not_worse_than_incumbent" in out.gate.failed_checks
    assert reg.current_pointer()["version"] == "nvda-v1"


def test_a_bad_first_candidate_is_rejected_and_nothing_serves(train, tmp_path):
    reg = Registry(tmp_path)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                                 tracking_uri=DEAD_TRACKING, fit_fn=inverted_fit)
    assert out.decision == lifecycle.REJECTED
    assert reg.load_current() is None


def test_training_is_blocked_without_enough_rows(tmp_path):
    small = features.training_frame(_series(n=330))
    reg = Registry(tmp_path)
    out = lifecycle.run_training(small, registry=reg, data_info=DATA_INFO,
                                 as_of=small.trained_through, tracking_uri=DEAD_TRACKING,
                         fit_fn=fast_fit)
    assert out.decision == lifecycle.BLOCKED
    assert "INSUFFICIENT_DATA" in out.reason
    assert reg.versions() == [] and reg.audit_entries() == []


def test_a_candidate_trained_beyond_as_of_is_rejected(train, tmp_path):
    reg = Registry(tmp_path)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO,
                                 as_of="2000-01-01", tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    assert out.decision == lifecycle.REJECTED
    assert out.gate.failed_checks == ["cutoff_not_after_as_of"]


def test_rows_visible_up_to_drops_labels_after_as_of(train):
    cut = train.label_dates.iloc[500].date().isoformat()
    visible = lifecycle.rows_visible_up_to(train, cut)
    assert len(visible) == 501
    assert visible.label_dates.max().date().isoformat() == cut


def test_promotion_is_recorded_in_mlflow(train, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    reg = Registry(tmp_path / "models")
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO,
                                 as_of=_as_of(train), tracking_uri=uri, trigger="test")
    assert out.promoted and out.mlflow_run_id and out.mlflow_error is None
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(out.mlflow_run_id)
    assert run.data.tags["decision"] == "PROMOTED"
    assert run.data.tags["candidate_version"] == "nvda-v1"
    assert run.data.tags["trigger"] == "test"
    assert "holdout_candidate_brier" in run.data.metrics
    assert reg.manifest("nvda-v1")["mlflow_run_id"] == out.mlflow_run_id

def test_promoted_manifest_carries_a_calibrated_drift_reference(train, tmp_path):
    reg = Registry(tmp_path)
    out = lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                                 tracking_uri=DEAD_TRACKING, fit_fn=fast_fit,
                                 bars=data.bars_from_frame(_series()))
    assert out.promoted
    ref = reg.manifest("nvda-v1")["drift_reference"]
    assert ref["through"] <= train.trained_through
    assert ref["calibration"]["source"] == "calibrated"
    assert ref["perf_calibration"]["source"] == "calibrated"
    assert ref["perf_threshold"] >= policy.DRIFT_PERF_FLOOR
    assert set(ref["thresholds"]) == {"standard", "fast"}
    assert len(ref["returns"]) == policy.DRIFT_REFERENCE_ROWS


def test_manifest_has_no_drift_reference_when_bars_are_not_supplied(train, tmp_path):
    reg = Registry(tmp_path)
    lifecycle.run_training(train, registry=reg, data_info=DATA_INFO, as_of=_as_of(train),
                           tracking_uri=DEAD_TRACKING, fit_fn=fast_fit)
    assert "drift_reference" not in reg.manifest("nvda-v1")
