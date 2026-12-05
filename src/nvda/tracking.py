"""MLflow tracking for training runs. A tracking failure never breaks training."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import joblib

from nvda import policy
from nvda.model import FitReport

DEFAULT_EXPERIMENT = "nvda-direction"


def default_tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")


def git_commit() -> str:
    """Best-effort current commit; 'unknown' where git or the repo is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _prepare_sqlite_dir(uri: str) -> None:
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)


def run_metrics(report: FitReport) -> dict[str, float]:
    """Flat metric dict for MLflow (NaN values are dropped)."""
    flat: dict[str, float] = {}
    for scope, metrics in {
        **{f"oof_{name}": m for name, m in report.walk_forward.metrics.items()},
        "oof_blend": report.blend_metrics,
    }.items():
        for key, value in metrics.items():
            if key == "coverage" or value != value:  # NaN check
                continue
            flat[f"{scope}_{key}"] = float(value)
    flat["oof_blend_brier_gain_vs_baseline"] = (
        report.walk_forward.metrics["baseline"]["brier"] - report.blend_metrics["brier"]
    )
    return flat


def log_training_run(
    report: FitReport,
    data_info: dict[str, Any],
    *,
    run_name: str,
    tracking_uri: str | None = None,
    experiment: str = DEFAULT_EXPERIMENT,
    extra_tags: dict[str, Any] | None = None,
    extra_metrics: dict[str, float] | None = None,
) -> tuple[str | None, str | None]:
    """Log one training run. Returns (run_id, error); run_id is None if logging failed."""
    uri = tracking_uri or default_tracking_uri()
    # Fail fast: an unreachable tracking server must not stall retraining for minutes.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    try:
        import mlflow

        _prepare_sqlite_dir(uri)
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "selected_model": report.selected,
                    "blend_weight": report.weight,
                    "train_rows": report.trained_rows,
                    "trained_through": report.trained_through,
                    "cv_splits": policy.CV_SPLITS,
                    "cv_gap_rows": policy.CV_GAP_ROWS,
                    "baseline_window": policy.BASELINE_WINDOW,
                    "n_features": len(report.model.feature_names),
                }
            )
            mlflow.log_metrics({**run_metrics(report), **(extra_metrics or {})})
            tags = {"git_commit": git_commit(),
                    **{f"data.{k}": str(v) for k, v in data_info.items()},
                    **{k: str(v) for k, v in (extra_tags or {}).items()}}
            mlflow.set_tags(tags)
            with tempfile.TemporaryDirectory() as tmp:
                model_path = Path(tmp) / "model.joblib"
                joblib.dump(report.model, model_path)
                mlflow.log_artifact(str(model_path))
                summary = Path(tmp) / "summary.json"
                summary.write_text(
                    json.dumps(
                        {"selected": report.selected, "weight": report.weight,
                         "metrics": run_metrics(report), "data": data_info},
                        indent=2, sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                mlflow.log_artifact(str(summary))
            return run.info.run_id, None
    except Exception as exc:  # noqa: BLE001 - tracking must never break training
        return None, f"{type(exc).__name__}: {exc}"
