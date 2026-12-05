"""Reproduce the evidence behind the frozen drift thresholds (policy.py).

Part 1, false alarms: replay the real NVDA history. For many start points the reference (and
its calibrated thresholds) uses only the sessions up to the start, and the detector then runs
on each following session for a whole replay horizon, exactly as the agent
would. Any confirmed DETECTED here is a false alarm.

Part 2, detection delay: apply a known shift to the sessions after the start point (a synthetic
transform of the real series) and count the events until the alert is confirmed.

Run:  PYTHONPATH=src python scripts/calibrate_drift.py [--data data/nvda.csv] [--out PATH]
It prints a summary and writes evidence/drift_calibration.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from nvda import drift, policy
from nvda.data import load_bars_csv, validate_bars

HORIZON = 120   # events per replay (a session is far shorter than this)
STEP = 10       # spacing between start points
SHIFT_STARTS = 12


def replay(bars: list[dict[str, Any]], t0: int, horizon: int) -> dict[str, Any]:
    """Run the detector on events t0+1 .. t0+horizon with the reference frozen at t0."""
    reference = drift.build_reference(bars[: t0 + 1])
    tracker = drift.DriftTracker()
    raw_fired = 0
    first_detected: int | None = None
    maxima: dict[str, float] = {}
    for step in range(1, horizon + 1):
        end = t0 + step
        if end >= len(bars):
            break
        reading = drift.check_data_drift(reference, bars[: end + 1])
        out = tracker.update(reading.fired, insufficient=reading.insufficient)
        raw_fired += int(reading.fired)
        for c in reading.checks:
            key = f"{c.tier}:{c.series}"
            maxima[key] = max(maxima.get(key, 0.0), c.effect)
        if out.opened and first_detected is None:
            first_detected = step
    return {"raw_fired": raw_fired, "first_detected": first_detected, "maxima": maxima}


def shifted(bars: list[dict[str, Any]], t0: int, kind: str, magnitude: float
            ) -> list[dict[str, Any]]:
    """Copy of bars where sessions after t0 follow the given regime. OHLC stays valid."""
    out = [dict(b) for b in bars[: t0 + 1]]
    prev_close = out[-1]["close"]
    for i in range(t0 + 1, len(bars)):
        src = bars[i]
        log_ret = math.log(src["close"] / bars[i - 1]["close"])
        if kind == "volatility":
            log_ret *= magnitude
        elif kind == "return":
            log_ret += math.log1p(magnitude)
        close = prev_close * math.exp(log_ret)
        scale = close / src["close"]
        row = {"date": src["date"], "open": src["open"] * scale, "high": src["high"] * scale,
               "low": src["low"] * scale, "close": close, "volume": src["volume"]}
        if kind == "volume":
            row["volume"] = int(src["volume"] * magnitude)
        out.append(row)
        prev_close = close
    return out


def pct(values: list[float | int], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nvda.csv")
    ap.add_argument("--out", default="evidence/drift_calibration.json")
    args = ap.parse_args()

    bars = validate_bars(load_bars_csv(args.data)).clean
    n = len(bars)
    first = policy.DRIFT_REFERENCE_ROWS + policy.DRIFT_STANDARD_WINDOW
    starts = list(range(first, n - 30, STEP))

    # ---- part 1: false alarms on unshifted real data ----
    results = [replay(bars, t0, HORIZON) for t0 in starts]
    events = sum(min(HORIZON, n - 1 - t0) for t0 in starts)
    natural: dict[str, float] = {}
    for r in results:
        for key, value in r["maxima"].items():
            natural[key] = max(natural.get(key, 0.0), value)
    false_alarms = [t0 for t0, r in zip(starts, results, strict=True)
                    if r["first_detected"] is not None]
    summary: dict[str, Any] = {
        "rows": n, "horizon_events": HORIZON, "start_points": len(starts),
        "events_evaluated": events,
        "raw_firing_events": sum(r["raw_fired"] for r in results),
        "alarmed_start_points": len(false_alarms),
        "distinct_alarm_sessions": sorted({bars[t0 + r["first_detected"]]["date"]
                                           for t0, r in zip(starts, results, strict=True)
                                           if r["first_detected"] is not None}),
        "natural_maxima": {k: round(v, 3) for k, v in sorted(natural.items())},
        "note": "each start point calibrates only on sessions before it (out-of-time)",
    }
    deployed = drift.build_reference(bars)
    summary["deployed_thresholds"] = deployed["thresholds"]
    summary["deployed_calibration"] = deployed["calibration"]
    # ---- part 2: detection delay under known shifts ----
    shift_starts = starts[:: max(1, len(starts) // SHIFT_STARTS)][:SHIFT_STARTS]
    scenarios: list[tuple[str, str, float]] = [
        ("volatility x2", "volatility", 2.0), ("volatility x3", "volatility", 3.0),
        ("volume x3", "volume", 3.0), ("volume x5", "volume", 5.0),
        ("return +0.4%/day", "return", 0.004), ("return +1%/day", "return", 0.01)]
    delays: dict[str, Any] = {}
    for label, kind, magnitude in scenarios:
        found: list[int] = []
        for t0 in shift_starts:
            r = replay(shifted(bars, t0, kind, magnitude), t0, 60)
            if r["first_detected"] is not None:
                found.append(r["first_detected"])
        delays[label] = {"detected": f"{len(found)}/{len(shift_starts)}",
                         "median_events": pct(found, 50), "p90_events": pct(found, 90),
                         "max_events": max(found) if found else None}
    summary["detection_delay"] = delays

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


