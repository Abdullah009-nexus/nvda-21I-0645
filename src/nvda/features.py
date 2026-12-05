"""Past-only features and next-session labels.

Every feature at row t is computed from rows <= t (trailing windows, no centering),
so appending or altering later rows can never change an earlier feature.
The label at row t looks one session ahead and exists only for training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RETURN_LAGS = (1, 2, 3, 5)
ROLL_WINDOWS = (5, 10, 20)

FEATURE_NAMES = (
    [f"ret_{k}" for k in RETURN_LAGS]
    + ["ret_1_lag1", "ret_1_lag2"]
    + [f"ret_mean_{w}" for w in ROLL_WINDOWS]
    + [f"ret_std_{w}" for w in ROLL_WINDOWS]
    + ["range_close", "close_ma20", "vol_z20", "gap"]
)

# Rows needed before every feature is defined (20-day windows over 1-day returns).
WARMUP_ROWS = 21


@dataclass
class TrainingFrame:
    """Aligned training data. label_date is the session the label was read from."""

    X: pd.DataFrame
    y: pd.Series
    dates: pd.Series
    label_dates: pd.Series

    @property
    def trained_through(self) -> str | None:
        """Latest observation date used in fitting, including label sessions."""
        if self.label_dates.empty:
            return None
        return self.label_dates.max().date().isoformat()

    def __len__(self) -> int:
        return len(self.y)

    def iloc(self, start: int, stop: int) -> "TrainingFrame":
        """Rows [start, stop) as a new frame with a fresh index."""
        def cut(obj):
            return obj.iloc[start:stop].reset_index(drop=True)

        return TrainingFrame(cut(self.X), cut(self.y), cut(self.dates), cut(self.label_dates))


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values("date", kind="stable").reset_index(drop=True)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Features for every row, using only that row and earlier ones.

    Input: validated bars with columns date, open, high, low, close, volume.
    Output: a frame with a date column plus FEATURE_NAMES (NaN during warm-up).
    """
    f = _sorted(frame)
    close = f["close"].astype(float)
    log_close = np.log(close)
    ret1 = log_close.diff()

    out = pd.DataFrame({"date": f["date"]})
    for k in RETURN_LAGS:
        out[f"ret_{k}"] = log_close.diff(k)
    out["ret_1_lag1"] = ret1.shift(1)
    out["ret_1_lag2"] = ret1.shift(2)
    for w in ROLL_WINDOWS:
        out[f"ret_mean_{w}"] = ret1.rolling(w).mean()
    for w in ROLL_WINDOWS:
        out[f"ret_std_{w}"] = ret1.rolling(w).std()
    out["range_close"] = (f["high"].astype(float) - f["low"].astype(float)) / close
    out["close_ma20"] = close / close.rolling(20).mean() - 1.0

    log_volume = np.log1p(f["volume"].astype(float))
    vol_mean = log_volume.rolling(20).mean()
    vol_std = log_volume.rolling(20).std()
    out["vol_z20"] = ((log_volume - vol_mean) / vol_std).mask(vol_std == 0, 0.0)

    out["gap"] = f["open"].astype(float) / close.shift(1) - 1.0
    return out


def make_labels(frame: pd.DataFrame) -> pd.Series:
    """1.0 if the next session closes above this one, else 0.0 (ties are DOWN).

    The last row has no known next session, so its label is NaN.
    """
    close = _sorted(frame)["close"].astype(float)
    nxt = close.shift(-1)
    labels = (nxt > close).astype(float)
    labels[nxt.isna()] = np.nan
    return labels


def training_frame(frame: pd.DataFrame) -> TrainingFrame:
    """Rows that have complete features and a known label."""
    f = _sorted(frame)
    feats = build_features(f)
    labels = make_labels(f)
    label_dates = f["date"].shift(-1)
    keep = feats[FEATURE_NAMES].notna().all(axis=1) & labels.notna()
    return TrainingFrame(
        X=feats.loc[keep, FEATURE_NAMES].reset_index(drop=True),
        y=labels[keep].astype(int).reset_index(drop=True),
        dates=feats.loc[keep, "date"].reset_index(drop=True),
        label_dates=label_dates[keep].reset_index(drop=True),
    )


def latest_features(frame: pd.DataFrame) -> pd.DataFrame | None:
    """Single-row feature frame for the newest session, or None if not enough history."""
    feats = build_features(frame)
    if feats.empty:
        return None
    last = feats.iloc[[-1]]
    if last[FEATURE_NAMES].isna().any(axis=None):
        return None
    return last[FEATURE_NAMES].reset_index(drop=True)
