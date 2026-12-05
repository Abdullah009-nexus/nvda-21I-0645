"""Frozen decision criteria.

These are plain constants on purpose: nothing here is read from the environment,
so runtime configuration cannot change a decision rule during replay.
Rationale for each value is recorded in DECISIONS.md.
"""
from __future__ import annotations

# Baseline probability: UP fraction over the last 60 labelled sessions, clipped.
BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)
BASELINE_DEFAULT = 0.5  # used only when no labels exist at all

# Walk-forward evaluation (expanding window, past data only).
CV_SPLITS = 5
CV_MIN_TRAIN_ROWS = 250
CV_GAP_ROWS = 1  # rows dropped between train and test

# Blend of model and baseline probability: w * model + (1 - w) * baseline.
BLEND_WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

# Promotion gate: a candidate replaces the serving model only if all checks pass.
HOLDOUT_ROWS = 120  # most recent labelled sessions, never used to fit the evaluated model
GATE_MIN_ROWS = 250  # minimum labelled rows behind a candidate
GATE_BASELINE_MARGIN = 0.002  # candidate Brier may exceed the baseline by at most this
GATE_INCUMBENT_FACTOR = 1.02  # candidate Brier may exceed the incumbent's by at most 2%
# The incumbent is compared only on holdout rows it has never been fitted on. Below this
# many such rows there is no fair evidence, so that check passes and the baseline check decides.
GATE_MIN_INCUMBENT_ROWS = 30

# Probabilities are never allowed to be exactly 0 or 1 when scored with log loss.
PROBABILITY_EPS = 1e-6


# ---- Drift detection (justified in DECISIONS.md; evidence from scripts/calibrate_drift.py) ----
# Structure is frozen here. The MAGNITUDES are not guessed: for every model they are measured
# on that model's own training history by drift.calibrate_thresholds (the largest effect that
# ordinary markets produced, times a safety margin) and stored in the model manifest, so they
# adapt each time the model is retrained. Only the procedure, the margin and the floors below
# are constants.
#
# The reference is the serving model's most recent normal: its last 250 sessions of training
# data. A longer reference is useless because volume trends over the years.
DRIFT_REFERENCE_ROWS = 250
# A signal fires only when the change is BOTH statistically significant (two-sample KS test)
# AND practically large. Significance alone fires on ordinary NVDA market noise.
DRIFT_KS_ALPHA = 1e-3
DRIFT_STANDARD_WINDOW = 30   # a sustained change; significance and effect size both required
DRIFT_FAST_WINDOW = 10       # a violent shock; effect size only (too few points for KS)
# Calibration procedure: replay the history with many start points, each for a horizon of events.
DRIFT_CALIBRATION_HORIZON = 120
DRIFT_CALIBRATION_STEP = 10
DRIFT_CALIBRATION_MIN_STARTS = 20   # fewer replay start points than this: use the fallback
DRIFT_THRESHOLD_MARGIN = 1.25       # threshold = margin x largest natural effect, at least floor
# Effects: return_mean = |mean shift| in reference sd; volatility = mean |return| ratio (fires
# at ratio or 1 / ratio); volume = median volume ratio.
DRIFT_FLOORS = {
    "standard": {"return_mean": 0.4, "volatility": 1.5, "volume": 2.0},
    "fast": {"return_mean": 1.2, "volatility": 3.0, "volume": 3.0},
}
# Used only when the history is too short to calibrate; deliberately conservative.
DRIFT_FALLBACK = {
    "standard": {"return_mean": 0.8, "volatility": 2.5, "volume": 3.5},
    "fast": {"return_mean": 2.0, "volatility": 5.0, "volume": 5.0},
}
# Performance drift: mean (model Brier - baseline Brier) over the last matured forecasts. The
# threshold is the largest rolling excess seen in the model's own walk-forward predictions.
DRIFT_PERF_WINDOW = 30
DRIFT_PERF_MARGIN = 1.5
DRIFT_PERF_FLOOR = 0.01
DRIFT_PERF_FALLBACK = 0.02
# Alert life cycle, counted in processed events.
DRIFT_CONFIRM_EVENTS = 2            # consecutive firing events before DETECTED
DRIFT_COOLDOWN_EVENTS = 5           # re-alert / retry spacing while an episode stays active
DRIFT_SUPPRESS_AFTER_PROMOTE = 10   # quiet period after a new model is promoted
DRIFT_CLEAR_EVENTS = 10             # consecutive quiet events that close an episode
# A retrain needs this many matured forecasts observed after the estimated change point.
RETRAIN_MIN_POST_CHANGE = 10
