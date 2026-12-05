"""Drift detection: calibrated thresholds, shifts, quiet markets, bad data and the alert cycle."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nvda import drift, policy
from nvda.data import load_bars_csv, validate_bars

REAL_DATA = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"


def synthetic_bars(n: int, seed: int = 7, *, vol: float = 0.02, vol_mult: float = 1.0,
                   volume_mult: float = 1.0, drift_per_day: float = 0.0,
                   shift_from: int | None = None, start_close: float = 100.0
                   ) -> list[dict]:
    """Seeded random-walk bars. The regime change applies to rows at or after ``shift_from``."""
    rng = np.random.default_rng(seed)
    closes, volumes = [start_close], []
    shocks = rng.normal(0.0004, vol, n)
    base_volume = rng.lognormal(mean=16.0, sigma=0.3, size=n)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2012-01-02", periods=n)]
    bars = []
    for i in range(n):
        shifted = shift_from is not None and i >= shift_from
        ret = shocks[i] * (vol_mult if shifted else 1.0) + (drift_per_day if shifted else 0.0)
        close = closes[-1] * math.exp(ret)
        volume = base_volume[i] * (volume_mult if shifted else 1.0)
        bars.append({"date": dates[i], "open": closes[-1], "high": max(close, closes[-1]) * 1.001,
                     "low": min(close, closes[-1]) * 0.999, "close": close,
                     "volume": int(volume)})
        closes.append(close)
        volumes.append(volume)
    return bars


def first_detection(bars: list[dict], t0: int,
                    horizon: int) -> tuple[int | None, drift.DataReading]:
    """Replay events after ``t0`` with a reference from the history up to ``t0``."""
    reference = drift.build_reference(bars[: t0 + 1])
    assert reference is not None
    tracker = drift.DriftTracker()
    reading = None
    for step in range(1, horizon + 1):
        if t0 + step >= len(bars):
            break
        reading = drift.check_data_drift(reference, bars[: t0 + step + 1])
        if tracker.update(reading.fired, insufficient=reading.insufficient).opened:
            return step, reading
    return None, reading  # type: ignore[return-value]


# ---- reference and calibration -----------------------------------------------------------
def test_reference_needs_enough_history():
    assert drift.build_reference(synthetic_bars(60)) is None
    assert drift.build_reference(synthetic_bars(150)) is not None


def test_reference_uses_only_rows_up_to_through():
    bars = synthetic_bars(400)
    ref = drift.build_reference(bars, through=bars[299]["date"])
    assert ref["through"] == bars[299]["date"]
    assert ref["rows"] == policy.DRIFT_REFERENCE_ROWS


def test_short_history_falls_back_to_conservative_thresholds():
    ref = drift.build_reference(synthetic_bars(300))
    assert ref["calibration"]["source"] == "fallback"
    assert ref["thresholds"] == policy.DRIFT_FALLBACK


def test_long_history_is_calibrated_above_what_markets_do_naturally():
    cal = drift.calibrate_thresholds(synthetic_bars(900))
    assert cal["source"] == "calibrated" and cal["starts"] >= policy.DRIFT_CALIBRATION_MIN_STARTS
    for tier, series in cal["thresholds"].items():
        for name, value in series.items():
            floor = policy.DRIFT_FLOORS[tier][name]
            natural = cal["natural_max"][tier][name]
            assert value >= floor
            assert value >= policy.DRIFT_THRESHOLD_MARGIN * natural - 1e-3


def test_thresholds_are_measured_not_fixed():
    calm = drift.calibrate_thresholds(synthetic_bars(900, vol=0.01))
    rough = drift.calibrate_thresholds(synthetic_bars(900, vol=0.01, seed=11,
                                                      volume_mult=1.0, shift_from=500,
                                                      vol_mult=2.5))
    assert calm["thresholds"] != rough["thresholds"]


def test_perf_threshold_from_own_forecasts_has_a_floor_and_a_fallback():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200).astype(float)
    baseline = np.full(200, 0.5)
    good = drift.calibrate_perf_threshold(y, baseline, baseline)  # model == baseline: excess 0
    assert good["source"] == "calibrated" and good["threshold"] == policy.DRIFT_PERF_FLOOR
    noisy = np.clip(y * 0.0 + rng.uniform(0.2, 0.8, 200), 0, 1)
    worse = drift.calibrate_perf_threshold(y, noisy, baseline)
    assert worse["natural_max"] > 0
    assert worse["threshold"] >= policy.DRIFT_PERF_FLOOR
    assert drift.calibrate_perf_threshold(y[:10], baseline[:10], baseline[:10])[
        "source"] == "fallback"


# ---- data drift: quiet markets and real shifts -------------------------------------------
@pytest.mark.parametrize("seed", [3, 4])
def test_stationary_market_raises_no_alert(seed):
    bars = synthetic_bars(800, seed=seed)
    step, _ = first_detection(bars, 600, 150)
    assert step is None


@pytest.mark.parametrize("label,kwargs,within", [
    ("volatility x4", {"vol_mult": 4.0}, 40),
    ("volume x8", {"volume_mult": 8.0}, 25),
    ("return +2%/day", {"drift_per_day": 0.02}, 40),
])
def test_clear_shifts_are_detected_within_a_bounded_delay(label, kwargs, within):
    bars = synthetic_bars(800, shift_from=600, **kwargs)
    step, reading = first_detection(bars, 599, 100)
    assert step is not None and step <= within, label
    assert reading.fired and reading.reasons


def test_a_mild_change_is_not_flagged():
    bars = synthetic_bars(800, shift_from=600, vol_mult=1.15)
    step, _ = first_detection(bars, 599, 150)
    assert step is None


def test_a_single_noisy_event_does_not_raise_an_alert():
    tracker = drift.DriftTracker()
    assert tracker.update(True).opened is False
    assert tracker.update(False).active is False
    assert tracker.consecutive == 0


def test_bad_rows_are_data_quality_failures_not_drift():
    bars = synthetic_bars(800)
    ref = drift.build_reference(bars[:600])
    dirty = [dict(b) for b in bars]
    dirty[700]["close"] = None            # null close
    dirty[701] = dict(dirty[701], volume=-5)  # negative volume
    dirty.append(dict(dirty[-1]))         # duplicate date
    result = validate_bars(dirty)
    assert result.failures  # recorded as quality failures
    reading = drift.check_data_drift(ref, result.clean)
    assert reading.fired is False
    bad_dates = {dirty[700]["date"], dirty[701]["date"], dirty[-1]["date"]}
    assert bad_dates.isdisjoint(b["date"] for b in result.clean)  # excluded, not repaired


def test_too_little_data_is_insufficient_not_drift():
    ref = drift.build_reference(synthetic_bars(400))
    reading = drift.check_data_drift(ref, synthetic_bars(5))
    assert reading.insufficient and not reading.fired
    missing = drift.check_data_drift(None, synthetic_bars(100))
    assert missing.insufficient and missing.reasons == ["NO_REFERENCE"]
    assert drift.check_data_drift(ref, synthetic_bars(15)).insufficient is False  # fast tier ran


def test_reading_is_json_serialisable():
    import json
    ref = drift.build_reference(synthetic_bars(400))
    json.dumps(drift.check_data_drift(ref, synthetic_bars(400)).as_dict())
    json.dumps({k: v for k, v in ref.items() if k not in {"returns", "log_volume"}})


# ---- performance drift -------------------------------------------------------------------
def matured(n, model_p, baseline_p=0.5, outcome=1):
    return [{"model_p": model_p, "baseline_p": baseline_p, "outcome": outcome} for _ in range(n)]


def test_performance_needs_a_full_window():
    reading = drift.check_performance(matured(policy.DRIFT_PERF_WINDOW - 1, 0.1))
    assert reading.insufficient and not reading.fired


def test_a_model_worse_than_baseline_is_flagged_with_its_bias():
    reading = drift.check_performance(matured(policy.DRIFT_PERF_WINDOW, model_p=0.1))
    assert reading.fired and reading.brier_excess > 0.3 and reading.bias == pytest.approx(-0.9)


def test_a_model_as_good_as_baseline_is_not_flagged():
    assert not drift.check_performance(matured(policy.DRIFT_PERF_WINDOW, 0.5)).fired
    assert not drift.check_performance(matured(policy.DRIFT_PERF_WINDOW, 0.9)).fired  # better


def test_performance_threshold_is_the_models_own():
    rows = matured(policy.DRIFT_PERF_WINDOW, model_p=0.4)  # excess = 0.36 - 0.25 = 0.11
    assert drift.check_performance(rows, threshold=0.2).fired is False
    assert drift.check_performance(rows, threshold=0.05).fired is True


def test_serving_the_baseline_does_not_hide_a_failing_model():
    rows = [{"model_p": 0.1, "baseline_p": 0.5, "outcome": 1, "probability_up": 0.5}
            for _ in range(policy.DRIFT_PERF_WINDOW)]
    assert drift.check_performance(rows).fired


# ---- alert life cycle --------------------------------------------------------------------
def test_alert_opens_after_the_confirmation_count_and_is_actionable_once():
    tracker = drift.DriftTracker()
    outs = [tracker.update(True) for _ in range(policy.DRIFT_CONFIRM_EVENTS)]
    assert [o.opened for o in outs] == [False] * (policy.DRIFT_CONFIRM_EVENTS - 1) + [True]
    assert outs[-1].actionable and outs[-1].active


def test_alert_repeats_only_after_the_cooldown():
    tracker = drift.DriftTracker()
    for _ in range(policy.DRIFT_CONFIRM_EVENTS):
        tracker.update(True)
    flags = [tracker.update(True).actionable for _ in range(policy.DRIFT_COOLDOWN_EVENTS * 2)]
    expected = [(i + 1) % policy.DRIFT_COOLDOWN_EVENTS == 0
                for i in range(policy.DRIFT_COOLDOWN_EVENTS * 2)]
    assert flags == expected


def test_episode_closes_after_enough_quiet_events():
    tracker = drift.DriftTracker()
    for _ in range(policy.DRIFT_CONFIRM_EVENTS):
        tracker.update(True)
    outs = [tracker.update(False) for _ in range(policy.DRIFT_CLEAR_EVENTS)]
    assert outs[-1].cleared and not outs[-1].active
    assert not any(o.cleared for o in outs[:-1])


def test_quiet_event_in_the_middle_resets_the_confirmation():
    tracker = drift.DriftTracker()
    tracker.update(True)
    tracker.update(False)
    assert tracker.update(True).opened is False


def test_insufficient_events_neither_confirm_nor_clear():
    tracker = drift.DriftTracker()
    tracker.update(True)
    tracker.update(False, insufficient=True)
    assert tracker.consecutive == 1  # not reset by an event that could not be judged
    assert tracker.update(True).opened is True


def test_promotion_closes_the_episode_and_mutes_alerts_for_a_while():
    tracker = drift.DriftTracker()
    for _ in range(policy.DRIFT_CONFIRM_EVENTS):
        tracker.update(True)
    tracker.on_promotion()
    muted = [tracker.update(True) for _ in range(policy.DRIFT_SUPPRESS_AFTER_PROMOTE)]
    assert not any(o.opened for o in muted) and all(o.suppressed for o in muted)
    reopened = [tracker.update(True).opened for _ in range(policy.DRIFT_CONFIRM_EVENTS)]
    assert reopened[-1] is True


# ---- real NVDA history -------------------------------------------------------------------
needs_data = pytest.mark.skipif(not REAL_DATA.exists(), reason="data/nvda.csv not pulled")


@needs_data
@pytest.mark.parametrize("start", [400, 600])
def test_real_nvda_history_raises_no_false_alert(start):
    bars = validate_bars(load_bars_csv(REAL_DATA)).clean
    step, _ = first_detection(bars, start, 120)
    assert step is None


@needs_data
def test_real_volume_surge_of_january_2017_is_detected():
    bars = validate_bars(load_bars_csv(REAL_DATA)).clean
    t0 = next(i for i, b in enumerate(bars) if b["date"] >= "2016-12-29")
    step, reading = first_detection(bars, t0, 20)
    assert step is not None and "fast:volume" in reading.reasons



def test_a_flat_window_gives_a_finite_effect_and_never_crashes():
    ref = drift.build_reference(synthetic_bars(400))
    flat = synthetic_bars(400)
    for bar in flat[-12:]:  # ten-plus identical closes: zero volatility in the fast window
        bar.update(open=100.0, high=100.0, low=100.0, close=100.0)
    reading = drift.check_data_drift(ref, flat)
    assert all(np.isfinite(c.effect) for c in reading.checks)
