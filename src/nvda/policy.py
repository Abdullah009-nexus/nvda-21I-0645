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

# Probabilities are never allowed to be exactly 0 or 1 when scored with log loss.
PROBABILITY_EPS = 1e-6
