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
