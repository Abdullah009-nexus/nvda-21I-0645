"""Train a candidate, test it on a holdout, and promote or reject it.

Order of operations (each step is independent of MLflow being reachable):
1. fit an evaluation model on all but the most recent rows and score it on that holdout;
2. fit the candidate to serve on every row;
3. run the fixed gate against the baseline and the serving model on the same holdout;
4. log the run to MLflow, then promote (registry pointer switches) or reject (audit record).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from nvda import drift, policy, tracking
from nvda.features import TrainingFrame
from nvda.gate import GateResult, evaluate_gate
from nvda.model import FitReport, fit_pipeline, rolling_baseline
from nvda.registry import Registry

PROMOTED = "PROMOTED"
REJECTED = "REJECTED"
BLOCKED = "BLOCKED"


@dataclass
class Outcome:
    decision: str
    candidate_version: str | None = None
    serving_version: str | None = None
    reason: str = ""
    gate: GateResult | None = None
    mlflow_run_id: str | None = None
    mlflow_error: str | None = None
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def promoted(self) -> bool:
        return self.decision == PROMOTED


def _holdout_split(n_rows: int) -> tuple[int, int]:
    """Return (rows used to fit the evaluation model, first holdout row)."""
    first_holdout = n_rows - policy.HOLDOUT_ROWS
    return first_holdout - policy.CV_GAP_ROWS, first_holdout


def run_training(
    train: TrainingFrame,
    *,
    registry: Registry,
    data_info: dict[str, Any],
    as_of: str,
    tracking_uri: str | None = None,
    trigger: str = "manual",
    fit_fn: Callable[[TrainingFrame], FitReport] = fit_pipeline,
    bars: list[dict[str, Any]] | None = None,
) -> Outcome:
    """Train, gate and (if it passes) promote. Never raises for data or tracking problems.

    When the validated ``bars`` behind ``train`` are given, the manifest also stores the
    model's drift reference with thresholds calibrated on that history, so drift is judged
    against what this particular model was trained on.
    """
    n = len(train)
    fit_rows, first_holdout = _holdout_split(n)
    incumbent = registry.load_current()
    serving_version = incumbent.version if incumbent else None

    if n < policy.GATE_MIN_ROWS or fit_rows < policy.CV_MIN_TRAIN_ROWS + policy.CV_SPLITS + 1:
        return Outcome(BLOCKED, serving_version=serving_version,
                       reason=f"INSUFFICIENT_DATA: {n} labelled rows")

    try:
        eval_report = fit_fn(train.iloc(0, fit_rows))
        report = fit_fn(train)
    except ValueError as exc:
        return Outcome(BLOCKED, serving_version=serving_version, reason=f"TRAIN_FAILED: {exc}")

    y = train.y.to_numpy()
    baseline_all = rolling_baseline(y)
    holdout = train.iloc(first_holdout, n)
    baseline_p = baseline_all[first_holdout:]
    candidate_p = eval_report.model.predict_many(holdout.X, baseline_p)
    incumbent_p = None
    incumbent_unseen = None
    if incumbent is not None:
        incumbent_p = incumbent.model.predict_many(holdout.X, baseline_p)
        seen_through = incumbent.manifest.get("trained_through")
        if seen_through:
            incumbent_unseen = (holdout.label_dates > np.datetime64(seen_through)).to_numpy()
        else:  # unknown cutoff: assume it saw everything, so no fair comparison exists
            incumbent_unseen = np.zeros(len(holdout), dtype=bool)

    gate = evaluate_gate(
        n_train_rows=n,
        trained_through=train.trained_through,
        as_of=as_of,
        y_holdout=holdout.y.to_numpy(),
        candidate_p=candidate_p,
        baseline_p=baseline_p,
        incumbent_p=incumbent_p,
        incumbent_unseen=incumbent_unseen,
    )

    version = registry.next_version()
    decision = PROMOTED if gate.passed else REJECTED
    extra_metrics = {
        f"holdout_{key}": value for key, value in gate.metrics.items() if value is not None
    }
    run_id, mlflow_error = tracking.log_training_run(
        report,
        data_info,
        run_name=f"train-{version}",
        tracking_uri=tracking_uri,
        extra_tags={"candidate_version": version, "decision": decision, "trigger": trigger,
                    "failed_checks": ",".join(gate.failed_checks) or "none",
                    "serving_version": serving_version or "none"},
        extra_metrics=extra_metrics,
    )

    manifest = {
        "selected_model": report.selected,
        "blend_weight": report.weight,
        "trained_through": train.trained_through,
        "trained_rows": n,
        "as_of": as_of,
        "trigger": trigger,
        "data": data_info,
        "mlflow_run_id": run_id,
        "mlflow_error": mlflow_error,
        "validation": {
            "oof_baseline": report.walk_forward.metrics["baseline"],
            "oof_blend": report.blend_metrics,
            "holdout_rows": policy.HOLDOUT_ROWS,
            **{f"holdout_{k}": v for k, v in gate.metrics.items()},
        },
        "gate": gate.as_dict(),
    }
    if bars is not None:
        wf = report.walk_forward
        blend = report.weight * wf.model_p[report.selected] + (1 - report.weight) * wf.baseline_p
        reference = drift.build_reference(
            bars, through=train.trained_through,
            perf=(wf.y_true.astype(float), blend, wf.baseline_p))
        if reference is not None:
            manifest["drift_reference"] = reference

    if gate.passed:
        stored = registry.register(version, report.model, manifest)
        registry.promote(
            version,
            {"model_sha256": stored["model_sha256"], "gate": gate.as_dict(),
             "mlflow_run_id": run_id, "trigger": trigger},
        )
        return Outcome(PROMOTED, candidate_version=version, serving_version=version,
                       reason="all gate checks passed", gate=gate, mlflow_run_id=run_id,
                       mlflow_error=mlflow_error, manifest=stored)

    registry.record_rejection(
        version,
        {"failed_checks": gate.failed_checks, "gate": gate.as_dict(), "mlflow_run_id": run_id,
         "trigger": trigger, "trained_through": train.trained_through},
    )
    return Outcome(REJECTED, candidate_version=version, serving_version=serving_version,
                   reason="failed: " + ", ".join(gate.failed_checks), gate=gate,
                   mlflow_run_id=run_id, mlflow_error=mlflow_error, manifest=manifest)


def rows_visible_up_to(train: TrainingFrame, as_of: str) -> TrainingFrame:
    """Rows whose label session is on or before as_of (guards against future labels)."""
    keep = (train.label_dates <= np.datetime64(as_of)).to_numpy()
    last = int(keep.sum())
    return train.iloc(0, last)
