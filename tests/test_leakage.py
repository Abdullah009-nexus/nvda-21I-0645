import numpy as np
import pandas as pd
import pytest

from nvda import data, features


def _bars(n=80, seed=0, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n)
    frame = pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close,
         "volume": volume}
    )
    return frame


@pytest.fixture(scope="module")
def frame():
    return _bars()


def test_feature_columns_match_the_declared_names(frame):
    feats = features.build_features(frame)
    assert list(feats.columns) == ["date"] + features.FEATURE_NAMES
    assert len(feats) == len(frame)


def test_features_are_undefined_only_during_warmup(frame):
    feats = features.build_features(frame)
    complete = feats[features.FEATURE_NAMES].notna().all(axis=1)
    assert not complete.iloc[: features.WARMUP_ROWS - 1].any()
    assert complete.iloc[features.WARMUP_ROWS :].all()


@pytest.mark.parametrize("t", [25, 40, 60, 79])
def test_features_at_t_ignore_all_later_rows_removed(frame, t):
    full = features.build_features(frame)
    truncated = features.build_features(frame.iloc[: t + 1])
    pd.testing.assert_series_equal(
        full.iloc[t][features.FEATURE_NAMES].astype(float),
        truncated.iloc[t][features.FEATURE_NAMES].astype(float),
        check_names=False,
    )


@pytest.mark.parametrize("t", [25, 40, 60])
def test_features_at_t_ignore_later_rows_altered(frame, t):
    tampered = frame.copy()
    for col in ["open", "high", "low", "close"]:
        tampered.loc[tampered.index > t, col] = 1e6
    tampered.loc[tampered.index > t, "volume"] = 999_999_999
    clean = features.build_features(frame)
    changed = features.build_features(tampered)
    pd.testing.assert_frame_equal(
        clean.iloc[: t + 1][features.FEATURE_NAMES],
        changed.iloc[: t + 1][features.FEATURE_NAMES],
    )


def test_label_is_up_only_when_next_close_is_higher():
    frame = pd.DataFrame(
        {"date": pd.bdate_range("2025-03-05", periods=4),
         "open": [1.0] * 4, "high": [9.0] * 4, "low": [0.5] * 4,
         "close": [120.0, 123.0, 125.0, 121.0], "volume": [1] * 4}
    )
    labels = features.make_labels(frame)
    assert labels.iloc[:3].tolist() == [1.0, 1.0, 0.0]
    assert np.isnan(labels.iloc[3])


def test_a_tie_is_labelled_down():
    frame = pd.DataFrame(
        {"date": pd.bdate_range("2025-03-05", periods=3),
         "open": [1.0] * 3, "high": [9.0] * 3, "low": [0.5] * 3,
         "close": [100.0, 100.0, 101.0], "volume": [1] * 3}
    )
    labels = features.make_labels(frame)
    assert labels.iloc[0] == 0.0
    assert labels.iloc[1] == 1.0


def test_the_final_row_never_has_a_label(frame):
    labels = features.make_labels(frame)
    assert np.isnan(labels.iloc[-1])
    assert labels.iloc[:-1].notna().all()


def test_label_changes_with_next_close_but_features_do_not(frame):
    t = 40
    tampered = frame.copy()
    tampered.loc[t + 1, "close"] = frame.loc[t, "close"] * 0.5
    tampered.loc[t + 1, "low"] = tampered.loc[t + 1, "close"] * 0.9
    assert features.make_labels(tampered).iloc[t] == 0.0
    pd.testing.assert_frame_equal(
        features.build_features(frame).iloc[: t + 1][features.FEATURE_NAMES],
        features.build_features(tampered).iloc[: t + 1][features.FEATURE_NAMES],
    )


def test_training_frame_never_uses_a_label_date_beyond_the_data(frame):
    train = features.training_frame(frame)
    assert len(train) == len(frame) - features.WARMUP_ROWS
    assert train.label_dates.max() == frame["date"].max()
    assert train.trained_through == frame["date"].max().date().isoformat()
    assert (train.label_dates > train.dates).all()
    assert train.X.notna().all(axis=None)
    assert set(train.y.unique()) <= {0, 1}


def test_training_cutoff_never_exceeds_as_of(frame):
    as_of = frame["date"].iloc[60]
    known = frame[frame["date"] <= as_of]
    train = features.training_frame(known)
    assert pd.Timestamp(train.trained_through) <= as_of


def test_latest_features_equal_the_last_feature_row(frame):
    latest = features.latest_features(frame)
    expected = features.build_features(frame).iloc[[-1]][features.FEATURE_NAMES]
    pd.testing.assert_frame_equal(latest, expected.reset_index(drop=True))


def test_latest_features_is_none_without_enough_history():
    assert features.latest_features(_bars(n=10)) is None


def test_unsorted_input_gives_the_same_features(frame):
    shuffled = frame.sample(frac=1.0, random_state=3)
    pd.testing.assert_frame_equal(
        features.build_features(frame), features.build_features(shuffled)
    )


def test_zero_volume_variation_gives_zero_volume_zscore():
    flat = _bars(n=40)
    flat["volume"] = 1_000_000
    z = features.build_features(flat)["vol_z20"].dropna()
    assert (z == 0.0).all()


def test_features_on_the_real_dataset_are_finite():
    path = "data/nvda.csv"
    try:
        bars = data.load_bars_csv(path)
    except FileNotFoundError:
        pytest.skip("data/nvda.csv not pulled (run dvc pull)")
    clean = data.validate_bars(bars).clean
    train = features.training_frame(data.frame_from_bars(clean))
    assert len(train) > 1000
    assert np.isfinite(train.X.to_numpy()).all()
    assert 0.4 < train.y.mean() < 0.65
