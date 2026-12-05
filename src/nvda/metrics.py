"""Prometheus metrics. One registry per Metrics object so tests never collide.

The six names required by the lab come first; the rest support the drift dashboards.
Labelled series are created up front so they are visible before the first event.
"""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

PREDICTION_STATUSES = ("PREDICTED", "ABSTAINED")
RETRAIN_OUTCOMES = ("promoted", "rejected", "failed")
DRIFT_SERIES = ("return_mean", "volatility", "volume")


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        # required by the contract
        self.predictions = Counter("nvda_predictions_total", "Accepted prediction records",
                                   ["status"], registry=r)
        self.validation_failures = Counter(
            "nvda_data_validation_failures_total", "Bars rejected by validation", registry=r)
        self.drift_detected = Gauge("nvda_drift_detected", "1 while a drift episode is open",
                                    registry=r)
        self.retrains = Counter("nvda_model_retrains_total", "Retraining results", ["outcome"],
                                registry=r)
        self.latency = Histogram("nvda_prediction_latency_seconds",
                                 "Event processing time, excluding polling", registry=r)
        self.submission_failures = Counter(
            "nvda_submission_failures_total", "Prediction submissions that failed", registry=r)
        # supporting
        self.safe_mode = Gauge("nvda_safe_mode", "1 while the baseline is served", registry=r)
        self.retrain_blocked = Counter("nvda_retrain_blocked_total",
                                       "Retrain requests held back by the data guard", registry=r)
        self.drift_effect = Gauge("nvda_drift_effect", "Latest standard-window effect size",
                                  ["series"], registry=r)
        self.drift_pvalue = Gauge("nvda_drift_pvalue", "Latest standard-window KS p-value",
                                  ["series"], registry=r)
        self.brier_excess = Gauge("nvda_rolling_brier_excess",
                                  "Rolling model Brier minus baseline Brier", registry=r)
        self.model_info = Gauge("nvda_model_info", "Serving model version", ["version"],
                                registry=r)
        self.last_event = Gauge("nvda_last_event_timestamp", "Unix time of the last event",
                                registry=r)
        self.evidence_pending = Gauge("nvda_evidence_pending", "Evidence waiting for delivery",
                                      registry=r)
        for status in PREDICTION_STATUSES:
            self.predictions.labels(status)
        for outcome in RETRAIN_OUTCOMES:
            self.retrains.labels(outcome)
        for name in DRIFT_SERIES:
            self.drift_effect.labels(name).set(0)
            self.drift_pvalue.labels(name).set(1)
        self.drift_detected.set(0)
        self.safe_mode.set(0)

    def set_model(self, version: str | None) -> None:
        self.model_info.clear()
        if version:
            self.model_info.labels(version).set(1)

    def render(self) -> bytes:
        return generate_latest(self.registry)
