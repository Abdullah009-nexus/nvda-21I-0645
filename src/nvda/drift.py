"""Drift detection: data drift, performance drift and the alert life cycle.

What counts as drift (and what does not):

* Malformed bars are a data-quality failure handled in ``data.validate_bars``. They never reach
  this module, so they can never be mistaken for drift.
* Data drift: the recent sessions no longer look like the serving model's reference (its last
  250 training sessions) in return level, volatility or traded volume.
* Performance drift: the model's matured forecasts score worse than the plain baseline.

A signal fires only when the change is both statistically significant and practically large.
"Practically large" is not a guess: ``calibrate_thresholds`` measures, on the model's own
training history, how large these effects get in ordinary markets, and sets each threshold a
fixed margin above that. The thresholds travel with the model (inside its reference), so a
retrained model brings freshly measured ones. All functions are pure; the only state is
``DriftTracker``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from nvda import policy

MIN_REFERENCE_RETURNS = 100
EPS = 1e-9
SERIES = ("return_mean", "volatility", "volume")


# ---- series and effects ------------------------------------------------------------------
def _series(bars: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Log returns, the volume of the session each return ends on, and those session dates."""
    closes = np.array([float(b["close"]) for b in bars], dtype=float)
    volumes = np.array([float(b["volume"]) for b in bars], dtype=float)
    dates = [str(b["date"]) for b in bars]
    if len(closes) < 2:
        return np.array([]), np.array([]), []
    return np.diff(np.log(closes)), volumes[1:], dates[1:]


def _ref_stats(returns: np.ndarray, volumes: np.ndarray) -> dict[str, float]:
    return {"ret_mean": float(returns.mean()), "ret_std": float(returns.std(ddof=1)),
            "abs_ret_mean": float(np.abs(returns).mean()),
            "volume_median": float(np.median(volumes))}


def _effects(ref: dict[str, Any], wr: np.ndarray, wv: np.ndarray) -> dict[str, float]:
    """Signed-free effect sizes of one window against the reference."""
    # guards: a flat window or a flat reference must give a finite effect, never a crash
    vol = max(float(np.abs(wr).mean() / max(ref["abs_ret_mean"], EPS)), EPS)
    return {
        "return_mean": abs(float((wr.mean() - ref["ret_mean"]) / max(ref["ret_std"], EPS))),
        "volatility": max(vol, 1.0 / vol),
        "volume": float(np.median(wv) / max(ref["volume_median"], 1.0)),
    }


# ---- calibration -------------------------------------------------------------------------
def calibrate_thresholds(bars: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure the natural size of each effect on this history and derive the thresholds.

    Replays the detector's own computation: for many start points the reference is the 250
    sessions before the start, and each of the next ``DRIFT_CALIBRATION_HORIZON`` sessions is
    compared through the standard and the fast window. The largest effect seen is what ordinary
    markets do; the threshold is that times a safety margin, never below a floor.
    """
    returns, volumes, _ = _series(bars)
    ref_rows, horizon = policy.DRIFT_REFERENCE_ROWS, policy.DRIFT_CALIBRATION_HORIZON
    windows = {"standard": policy.DRIFT_STANDARD_WINDOW, "fast": policy.DRIFT_FAST_WINDOW}
    starts = list(range(ref_rows, len(returns), policy.DRIFT_CALIBRATION_STEP))
    if len(starts) < policy.DRIFT_CALIBRATION_MIN_STARTS:
        return {"source": "fallback", "starts": len(starts), "events": 0,
                "natural_max": None, "margin": policy.DRIFT_THRESHOLD_MARGIN,
                "thresholds": {t: dict(v) for t, v in policy.DRIFT_FALLBACK.items()}}

    natural = {tier: dict.fromkeys(SERIES, 0.0) for tier in windows}
    events = 0
    for s in starts:
        ref = _ref_stats(returns[s - ref_rows:s], volumes[s - ref_rows:s])
        for e in range(s, min(s + horizon, len(returns))):
            events += 1
            for tier, w in windows.items():
                effects = _effects(ref, returns[e - w + 1:e + 1], volumes[e - w + 1:e + 1])
                for name in SERIES:
                    natural[tier][name] = max(natural[tier][name], effects[name])
    thresholds = {
        tier: {name: round(max(policy.DRIFT_FLOORS[tier][name],
                               policy.DRIFT_THRESHOLD_MARGIN * natural[tier][name]), 4)
               for name in SERIES}
        for tier in windows}
    return {"source": "calibrated", "starts": len(starts), "events": events,
            "natural_max": {t: {k: round(v, 4) for k, v in d.items()} for t, d in natural.items()},
            "margin": policy.DRIFT_THRESHOLD_MARGIN, "thresholds": thresholds}


def calibrate_perf_threshold(y: np.ndarray, model_p: np.ndarray,
                             baseline_p: np.ndarray) -> dict[str, Any]:
    """Performance-drift threshold from the model's own out-of-fold forecasts.

    ``excess`` is how much worse (positive) the model's squared error is than the baseline's.
    Its largest rolling mean over the performance window is what ordinary operation produces.
    """
    window = policy.DRIFT_PERF_WINDOW
    excess = (model_p - y) ** 2 - (baseline_p - y) ** 2
    if len(excess) < window:
        return {"source": "fallback", "threshold": policy.DRIFT_PERF_FALLBACK,
                "natural_max": None}
    rolling = np.convolve(excess, np.ones(window) / window, mode="valid")
    natural = float(rolling.max())
    return {"source": "calibrated", "natural_max": round(natural, 6),
            "threshold": round(max(policy.DRIFT_PERF_FLOOR, policy.DRIFT_PERF_MARGIN * natural), 6)}


# ---- reference ---------------------------------------------------------------------------
def build_reference(bars: list[dict[str, Any]], through: str | None = None, *,
                    perf: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
                    ) -> dict[str, Any] | None:
    """Reference statistics and calibrated thresholds for a model trained on ``bars``.

    ``bars`` must be validated, ascending and unique by date; only rows up to ``through`` are
    used. ``perf`` is optional ``(y, model_p, baseline_p)`` out-of-fold forecasts for the
    performance threshold. Returns None if there is too little history to describe a normal.
    """
    history = [b for b in bars if through is None or str(b["date"]) <= through]
    recent = history[-(policy.DRIFT_REFERENCE_ROWS + 1):]
    returns, volumes, dates = _series(recent)
    if len(returns) < MIN_REFERENCE_RETURNS:
        return None
    calibration = calibrate_thresholds(history)
    perf_cal = (calibrate_perf_threshold(*perf) if perf is not None else
                {"source": "fallback", "threshold": policy.DRIFT_PERF_FALLBACK,
                 "natural_max": None})
    return {
        **_ref_stats(returns, volumes),
        "rows": int(len(returns)),
        "through": dates[-1],
        "returns": [round(float(x), 8) for x in returns],
        "log_volume": [round(float(x), 6) for x in np.log(np.maximum(volumes, 1.0))],
        "thresholds": calibration["thresholds"],
        "calibration": {k: v for k, v in calibration.items() if k != "thresholds"},
        "perf_threshold": perf_cal["threshold"],
        "perf_calibration": perf_cal,
    }


# ---- data drift --------------------------------------------------------------------------
@dataclass
class SeriesCheck:
    series: str          # return_mean | volatility | volume
    tier: str            # standard | fast
    window: int
    effect: float
    threshold: float
    pvalue: float | None
    fired: bool


@dataclass
class DataReading:
    fired: bool
    insufficient: bool
    checks: list[SeriesCheck] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    window_end: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["checks"] = [
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}
            for c in out["checks"]]
        return out


def _ks_p(sample: np.ndarray, reference: np.ndarray) -> float:
    return float(stats.ks_2samp(sample, reference).pvalue)


def _tier_checks(ref: dict[str, Any], returns: np.ndarray, volumes: np.ndarray, *, tier: str,
                 window: int, use_ks: bool) -> list[SeriesCheck]:
    wr, wv = returns[-window:], volumes[-window:]
    effects = _effects(ref, wr, wv)
    limits = ref["thresholds"][tier]
    ref_r = np.asarray(ref["returns"], dtype=float)
    ref_lv = np.asarray(ref["log_volume"], dtype=float)
    pvalues: dict[str, float | None] = dict.fromkeys(SERIES)
    if use_ks:
        pvalues["return_mean"] = _ks_p(wr, ref_r)
        pvalues["volatility"] = _ks_p(np.abs(wr), np.abs(ref_r))
        pvalues["volume"] = _ks_p(np.log(np.maximum(wv, 1.0)), ref_lv)
    checks = []
    for name in SERIES:
        p = pvalues[name]
        significant = (p < policy.DRIFT_KS_ALPHA) if use_ks else True
        large = effects[name] >= limits[name]
        if name == "volume":  # only a surge counts; a quiet market is not a model risk
            large = large and float(np.median(wv)) >= ref["volume_median"]
        checks.append(SeriesCheck(name, tier, window, effects[name], limits[name], p,
                                  bool(large and significant)))
    return checks


def check_data_drift(reference: dict[str, Any] | None,
                     bars: list[dict[str, Any]]) -> DataReading:
    """Compare the newest sessions with the reference. ``bars`` are valid, ascending, unique."""
    if reference is None or "thresholds" not in reference:
        return DataReading(fired=False, insufficient=True, reasons=["NO_REFERENCE"])
    returns, volumes, dates = _series(bars)
    checks: list[SeriesCheck] = []
    if len(returns) >= policy.DRIFT_STANDARD_WINDOW:
        checks += _tier_checks(reference, returns, volumes, tier="standard",
                               window=policy.DRIFT_STANDARD_WINDOW, use_ks=True)
    if len(returns) >= policy.DRIFT_FAST_WINDOW:
        checks += _tier_checks(reference, returns, volumes, tier="fast",
                               window=policy.DRIFT_FAST_WINDOW, use_ks=False)
    if not checks:
        return DataReading(fired=False, insufficient=True, reasons=["INSUFFICIENT_SAMPLE"])
    reasons = [f"{c.tier}:{c.series}" for c in checks if c.fired]
    return DataReading(fired=bool(reasons), insufficient=False, checks=checks, reasons=reasons,
                       window_end=dates[-1])


# ---- performance drift -------------------------------------------------------------------
@dataclass
class PerformanceReading:
    fired: bool
    insufficient: bool
    n: int
    brier_excess: float | None   # mean(model Brier - baseline Brier); positive means worse
    bias: float | None           # mean(model probability - outcome)
    threshold: float | None = None

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def check_performance(matured: list[dict[str, Any]],
                      threshold: float | None = None) -> PerformanceReading:
    """Score the model, not what was served: safe mode must not hide a failing model."""
    limit = policy.DRIFT_PERF_FALLBACK if threshold is None else threshold
    rows = [m for m in matured if m.get("model_p") is not None and m.get("outcome") is not None]
    rows = rows[-policy.DRIFT_PERF_WINDOW:]
    n = len(rows)
    if n < policy.DRIFT_PERF_WINDOW:
        return PerformanceReading(False, True, n, None, None, limit)
    y = np.array([r["outcome"] for r in rows], dtype=float)
    model_p = np.array([r["model_p"] for r in rows], dtype=float)
    base_p = np.array([r["baseline_p"] for r in rows], dtype=float)
    excess = float(np.mean((model_p - y) ** 2 - (base_p - y) ** 2))
    return PerformanceReading(excess > limit, False, n, excess, float(np.mean(model_p - y)),
                              limit)


# ---- alert life cycle --------------------------------------------------------------------
@dataclass
class TrackerOutput:
    active: bool           # an episode is open (the DETECTED state)
    actionable: bool       # a retrain request should be raised on this event
    opened: bool           # the episode opened on this event
    cleared: bool          # the episode closed on this event
    suppressed: bool       # firing was ignored because a new model was just promoted


@dataclass
class DriftTracker:
    """Turns raw per-event firing into confirmed, rate-limited alerts."""

    consecutive: int = 0
    active: bool = False
    since_alert: int = 0
    suppress_left: int = 0
    quiet_streak: int = 0

    def update(self, fired: bool, *, insufficient: bool = False) -> TrackerOutput:
        suppressed = False
        if self.suppress_left > 0:
            self.suppress_left -= 1
            suppressed = fired
            fired = False
        if insufficient and not fired:
            return TrackerOutput(self.active, False, False, False, suppressed)

        opened = cleared = actionable = False
        if fired:
            self.consecutive += 1
            self.quiet_streak = 0
            if not self.active and self.consecutive >= policy.DRIFT_CONFIRM_EVENTS:
                self.active, opened, actionable = True, True, True
                self.since_alert = 0
            elif self.active:
                self.since_alert += 1
                if self.since_alert >= policy.DRIFT_COOLDOWN_EVENTS:
                    actionable, self.since_alert = True, 0
        else:
            self.consecutive = 0
            self.quiet_streak += 1
            if self.active and self.quiet_streak >= policy.DRIFT_CLEAR_EVENTS:
                self.active, cleared = False, True
                self.since_alert = 0
        return TrackerOutput(self.active, actionable, opened, cleared, suppressed)

    def on_promotion(self) -> None:
        """A new model is serving: close the episode and stay quiet for a while."""
        self.consecutive = 0
        self.active = False
        self.since_alert = 0
        self.quiet_streak = 0
        self.suppress_left = policy.DRIFT_SUPPRESS_AFTER_PROMOTE
