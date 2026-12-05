"""Promotion gate: decides whether a candidate may replace the serving model.

The criteria are the constants in nvda.policy and cannot be changed at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss

from nvda import policy


@dataclass
class GateResult:
    passed: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, float | None] = field(default_factory=dict)

    @property
    def failed_checks(self) -> list[str]:
        return [c["name"] for c in self.checks if not c["passed"]]

    def as_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": self.checks, "metrics": self.metrics}


def _check(name: str, passed: bool, value: Any, threshold: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "value": value, "threshold": threshold}


def evaluate_gate(
    *,
    n_train_rows: int,
    trained_through: str | None,
    as_of: str,
    y_holdout: np.ndarray,
    candidate_p: np.ndarray,
    baseline_p: np.ndarray,
    incumbent_p: np.ndarray | None = None,
    incumbent_unseen: np.ndarray | None = None,
) -> GateResult:
    """Run every check. All must pass for promotion; none is skipped on an earlier failure.

    incumbent_unseen marks the holdout rows the incumbent was never fitted on (default: all).
    The incumbent is judged only on those rows, so it gets no in-sample advantage.
    """
    cand = np.asarray(candidate_p, dtype=float)
    valid = bool(cand.size > 0 and np.isfinite(cand).all() and cand.min() >= 0 and cand.max() <= 1)

    checks = [
        _check("min_rows", n_train_rows >= policy.GATE_MIN_ROWS, n_train_rows,
               policy.GATE_MIN_ROWS),
        _check("cutoff_not_after_as_of",
               trained_through is not None and trained_through <= as_of, trained_through, as_of),
        _check("probabilities_valid", valid, valid, True),
    ]

    metrics: dict[str, float | None] = {"candidate_brier": None, "baseline_brier": None,
                                        "incumbent_brier": None}
    if valid:
        y = np.asarray(y_holdout, dtype=int)
        cand_brier = float(brier_score_loss(y, cand))
        base_brier = float(brier_score_loss(y, baseline_p))
        metrics["candidate_brier"] = cand_brier
        metrics["baseline_brier"] = base_brier
        limit = base_brier + policy.GATE_BASELINE_MARGIN
        checks.append(_check("not_worse_than_baseline", cand_brier <= limit, cand_brier, limit))

        if incumbent_p is None:
            checks.append(_check("not_worse_than_incumbent", True, None, "no incumbent"))
        else:
            unseen = (np.ones(len(y), dtype=bool) if incumbent_unseen is None
                      else np.asarray(incumbent_unseen, dtype=bool))
            n_unseen = int(unseen.sum())
            metrics["incumbent_unseen_rows"] = n_unseen
            if n_unseen < policy.GATE_MIN_INCUMBENT_ROWS:
                checks.append(_check(
                    "not_worse_than_incumbent", True, n_unseen,
                    f"needs {policy.GATE_MIN_INCUMBENT_ROWS} unseen rows; baseline check decides",
                ))
            else:
                cand_unseen = float(brier_score_loss(y[unseen], cand[unseen]))
                inc_brier = float(brier_score_loss(y[unseen], np.asarray(incumbent_p)[unseen]))
                metrics["incumbent_brier"] = inc_brier
                metrics["candidate_brier_unseen"] = cand_unseen
                limit = inc_brier * policy.GATE_INCUMBENT_FACTOR
                checks.append(_check("not_worse_than_incumbent", cand_unseen <= limit,
                                     cand_unseen, limit))
    else:
        checks.append(_check("not_worse_than_baseline", False, None, "needs valid probabilities"))
        checks.append(_check("not_worse_than_incumbent", False, None,
                             "needs valid probabilities"))

    return GateResult(passed=all(c["passed"] for c in checks), checks=checks, metrics=metrics)
