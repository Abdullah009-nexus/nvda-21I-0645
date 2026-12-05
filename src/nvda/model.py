"""Candidate models, the causal baseline and walk-forward evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nvda import policy
from nvda.features import FEATURE_NAMES, TrainingFrame


def baseline_probability(labels: np.ndarray | pd.Series) -> float:
    """UP fraction over up to the last 60 labels, clipped to [0.05, 0.95]."""
    values = np.asarray(labels, dtype=float)
    values = values[~np.isnan(values)][-policy.BASELINE_WINDOW :]
    if values.size == 0:
        return policy.BASELINE_DEFAULT
    low, high = policy.BASELINE_CLIP
    return float(np.clip(values.mean(), low, high))


def rolling_baseline(y: np.ndarray) -> np.ndarray:
    """Baseline for row t from labels of rows before t only (they have matured)."""
    return np.array([baseline_probability(y[:t]) for t in range(len(y))])


def _logistic() -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))


def _boosting() -> Any:
    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=80,
        l2_regularization=1.0,
        min_samples_leaf=40,
        random_state=0,
    )


CANDIDATES: dict[str, Callable[[], Any]] = {
    "logistic": _logistic,
    "boosting": _boosting,
}


def score(y_true: np.ndarray, p_up: np.ndarray) -> dict[str, float]:
    """Probability and direction metrics for forecasts that cover every row."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_up, dtype=float), 0.0, 1.0)
    direction = (p > 0.5).astype(int)
    both_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "coverage": 1.0,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(
            log_loss(y, np.clip(p, policy.PROBABILITY_EPS, 1 - policy.PROBABILITY_EPS),
                     labels=[0, 1])
        ),
        "accuracy": float(accuracy_score(y, direction)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y, direction)) if both_classes else float("nan")
        ),
        "auc": float(roc_auc_score(y, p)) if both_classes else float("nan"),
    }


def walk_forward_folds(
    n_rows: int,
    n_splits: int = policy.CV_SPLITS,
    min_train: int = policy.CV_MIN_TRAIN_ROWS,
    gap: int = policy.CV_GAP_ROWS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds: train rows end `gap` rows before the test block starts."""
    if n_rows <= min_train + gap + n_splits:
        raise ValueError(f"not enough rows ({n_rows}) for walk-forward evaluation")
    edges = np.linspace(min_train, n_rows, n_splits + 1).astype(int)
    folds = []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        train_idx = np.arange(0, start - gap)
        test_idx = np.arange(start, stop)
        folds.append((train_idx, test_idx))
    return folds


@dataclass
class WalkForwardResult:
    """Pooled out-of-sample forecasts for every candidate plus the baseline."""

    test_index: np.ndarray
    y_true: np.ndarray
    model_p: dict[str, np.ndarray]
    baseline_p: np.ndarray
    folds: int
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)


def walk_forward(
    train: TrainingFrame,
    candidates: dict[str, Callable[[], Any]] | None = None,
    n_splits: int = policy.CV_SPLITS,
) -> WalkForwardResult:
    """Fit each candidate on past rows only and forecast the following block."""
    candidates = candidates or CANDIDATES
    X = train.X[FEATURE_NAMES].to_numpy()
    y = train.y.to_numpy()
    baseline_all = rolling_baseline(y)

    folds = walk_forward_folds(len(y), n_splits=n_splits)
    test_index = np.concatenate([test for _, test in folds])
    preds: dict[str, list[np.ndarray]] = {name: [] for name in candidates}
    for train_idx, test_idx in folds:
        for name, factory in candidates.items():
            estimator = factory()
            estimator.fit(X[train_idx], y[train_idx])
            preds[name].append(estimator.predict_proba(X[test_idx])[:, 1])

    result = WalkForwardResult(
        test_index=test_index,
        y_true=y[test_index],
        model_p={name: np.concatenate(parts) for name, parts in preds.items()},
        baseline_p=baseline_all[test_index],
        folds=len(folds),
    )
    result.metrics["baseline"] = score(result.y_true, result.baseline_p)
    for name, p in result.model_p.items():
        result.metrics[name] = score(result.y_true, p)
    return result


def tune_blend_weight(
    y_true: np.ndarray, model_p: np.ndarray, baseline_p: np.ndarray
) -> tuple[float, float]:
    """Pick w in the fixed grid minimising Brier of w*model + (1-w)*baseline."""
    best_w, best_brier = 0.0, float("inf")
    for w in policy.BLEND_WEIGHT_GRID:
        brier = brier_score_loss(y_true, w * model_p + (1 - w) * baseline_p)
        if brier < best_brier - 1e-12:
            best_w, best_brier = w, float(brier)
    return best_w, best_brier


@dataclass
class ServingModel:
    """What gets saved and served: one estimator blended with the causal baseline."""

    name: str
    estimator: Any
    weight: float
    feature_names: list[str]

    def predict_many(self, features: pd.DataFrame, baseline_p: np.ndarray) -> np.ndarray:
        """Probabilities of UP for many rows. Always finite and within [0, 1]."""
        base = np.asarray(baseline_p, dtype=float)
        p_model = self.estimator.predict_proba(features[self.feature_names].to_numpy())[:, 1]
        p = self.weight * p_model + (1 - self.weight) * base
        p = np.where(np.isfinite(p), p, base)
        return np.clip(p, 0.0, 1.0)

    def predict_up(self, features_row: pd.DataFrame, baseline_p: float) -> float:
        """Probability of UP for one feature row. Always finite and within [0, 1]."""
        return float(self.predict_many(features_row, np.array([baseline_p]))[0])


@dataclass
class FitReport:
    """Everything worth logging about one fitted pipeline."""

    model: ServingModel
    selected: str
    weight: float
    walk_forward: WalkForwardResult
    blend_metrics: dict[str, float]
    trained_rows: int
    trained_through: str | None


def fit_pipeline(train: TrainingFrame, n_splits: int = policy.CV_SPLITS) -> FitReport:
    """Evaluate walk-forward, choose the best candidate and blend weight, refit on all rows."""
    wf = walk_forward(train, n_splits=n_splits)
    selected = min(CANDIDATES, key=lambda name: wf.metrics[name]["brier"])
    weight, _ = tune_blend_weight(wf.y_true, wf.model_p[selected], wf.baseline_p)
    blend_p = weight * wf.model_p[selected] + (1 - weight) * wf.baseline_p
    estimator = CANDIDATES[selected]()
    estimator.fit(train.X[FEATURE_NAMES].to_numpy(), train.y.to_numpy())
    return FitReport(
        model=ServingModel(selected, estimator, weight, list(FEATURE_NAMES)),
        selected=selected,
        weight=weight,
        walk_forward=wf,
        blend_metrics=score(wf.y_true, blend_p),
        trained_rows=len(train),
        trained_through=train.trained_through,
    )
