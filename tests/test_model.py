import numpy as np
import pandas as pd
import pytest

from nvda import features, model, policy


def _series(n=1000, phi=0.0, seed=1):
    """Daily bars whose returns follow AR(1): phi > 0 plants a real, learnable signal."""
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
def signal_train():
    return features.training_frame(_series(phi=0.6))


@pytest.fixture(scope="module")
def noise_train():
    return features.training_frame(_series(phi=0.0, seed=7))


def test_baseline_defaults_when_no_labels():
    assert model.baseline_probability([]) == policy.BASELINE_DEFAULT
    assert model.baseline_probability([np.nan, np.nan]) == policy.BASELINE_DEFAULT


def test_baseline_is_clipped_to_the_allowed_range():
    assert model.baseline_probability([1] * 80) == 0.95
    assert model.baseline_probability([0] * 80) == 0.05


def test_baseline_uses_only_the_last_60_labels():
    labels = [0] * 100 + [1] * 60
    assert model.baseline_probability(labels) == 0.95
    mixed = [0] * 100 + [1] * 30 + [0] * 30
    assert model.baseline_probability(mixed) == 0.5


def test_baseline_ignores_nan_labels():
    assert model.baseline_probability([1, 0, np.nan, 1]) == pytest.approx(2 / 3)


def test_rolling_baseline_uses_only_earlier_labels():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1] * 12)
    base = model.rolling_baseline(y)
    assert base[0] == policy.BASELINE_DEFAULT
    changed = y.copy()
    changed[50:] = 1 - changed[50:]
    np.testing.assert_allclose(base[:51], model.rolling_baseline(changed)[:51])


def test_walk_forward_folds_are_past_only_and_cover_the_test_region():
    folds = model.walk_forward_folds(1000, n_splits=5, min_train=250, gap=1)
    assert len(folds) == 5
    covered = np.concatenate([test for _, test in folds])
    np.testing.assert_array_equal(covered, np.arange(250, 1000))
    for train_idx, test_idx in folds:
        assert train_idx.max() + policy.CV_GAP_ROWS < test_idx.min()
        assert train_idx.min() == 0


def test_walk_forward_folds_reject_too_little_data():
    with pytest.raises(ValueError):
        model.walk_forward_folds(200)


def test_walk_forward_is_deterministic(noise_train):
    a = model.walk_forward(noise_train)
    b = model.walk_forward(noise_train)
    for name in model.CANDIDATES:
        np.testing.assert_array_equal(a.model_p[name], b.model_p[name])


def test_walk_forward_probabilities_are_valid(noise_train):
    wf = model.walk_forward(noise_train)
    for p in [*wf.model_p.values(), wf.baseline_p]:
        assert np.isfinite(p).all() and p.min() >= 0.0 and p.max() <= 1.0
    assert len(wf.y_true) == len(wf.baseline_p)


def test_pipeline_learns_a_planted_signal(signal_train):
    wf = model.walk_forward(signal_train)
    assert wf.metrics["logistic"]["brier"] < wf.metrics["baseline"]["brier"] - 0.02
    assert wf.metrics["logistic"]["auc"] > 0.6


def test_pipeline_does_not_invent_skill_on_noise(noise_train):
    wf = model.walk_forward(noise_train)
    assert wf.metrics["logistic"]["auc"] < 0.56


def test_fit_pipeline_selects_blend_and_predicts(signal_train):
    report = model.fit_pipeline(signal_train)
    assert report.weight in policy.BLEND_WEIGHT_GRID
    assert report.selected in model.CANDIDATES
    assert report.trained_rows == len(signal_train)
    assert report.trained_through == signal_train.trained_through
    assert report.blend_metrics["brier"] <= report.walk_forward.metrics["baseline"]["brier"]
    row = signal_train.X.iloc[[-1]]
    p = report.model.predict_up(row, baseline_p=0.5)
    assert 0.0 <= p <= 1.0 and np.isfinite(p)


def test_tune_blend_weight_trusts_a_perfect_model_and_distrusts_an_inverted_one():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    base = np.full(400, 0.5)
    w_good, _ = model.tune_blend_weight(y, y.astype(float), base)
    w_bad, _ = model.tune_blend_weight(y, 1.0 - y, base)
    assert w_good == 1.0
    assert w_bad == 0.0


def test_predict_up_falls_back_to_baseline_when_the_model_returns_nan():
    class Broken:
        def predict_proba(self, X):
            return np.array([[np.nan, np.nan]])

    serving = model.ServingModel("broken", Broken(), 1.0, ["a"])
    assert serving.predict_up(pd.DataFrame({"a": [1.0]}), baseline_p=0.4) == 0.4


def test_predict_up_is_clamped_to_unit_interval():
    class Wild:
        def predict_proba(self, X):
            return np.array([[-1.0, 3.0]])

    serving = model.ServingModel("wild", Wild(), 1.0, ["a"])
    assert serving.predict_up(pd.DataFrame({"a": [1.0]}), baseline_p=0.5) == 1.0


def test_score_reports_the_required_metrics():
    m = model.score(np.array([1, 0, 1, 0]), np.array([0.8, 0.3, 0.6, 0.4]))
    assert set(m) >= {"brier", "accuracy", "balanced_accuracy", "coverage", "auc", "log_loss"}
    assert m["accuracy"] == 1.0 and m["coverage"] == 1.0
