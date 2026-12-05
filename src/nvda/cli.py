"""Command line entry point: python -m nvda.cli <command>."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nvda import data


def _prepare_data(args: argparse.Namespace) -> int:
    rows = data.extract_symbol(args.raw, args.out, symbol=args.symbol, end_date=args.end)
    result = data.validate_bars(data.load_bars_csv(args.out))
    print(f"wrote {rows} rows to {args.out}; validation failures: {len(result.failures)}")
    print(f"file sha256: {data.sha256_file(args.out)}")
    return 0 if result.ok else 1


def _dvc_md5(pointer: str | None) -> str | None:
    """Read the md5 recorded in a .dvc pointer file, if one is given and exists."""
    if not pointer or not Path(pointer).exists():
        return None
    for line in Path(pointer).read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("- md5:"):
            return line.split(":", 1)[1].strip()
    return None


def _evaluate(args: argparse.Namespace) -> int:
    from nvda import features, model, tracking

    bars = data.load_bars_csv(args.data)
    result = data.validate_bars(bars)
    if not result.ok:
        print(f"refusing to train: {len(result.failures)} validation failures")
        return 1
    frame = data.frame_from_bars(result.clean)
    train = features.training_frame(frame)
    report = model.fit_pipeline(train)

    wf = report.walk_forward.metrics
    print(f"rows={len(train)} trained_through={train.trained_through} "
          f"selected={report.selected} weight={report.weight}")
    print(f"{'model':10s} {'brier':>7s} {'acc':>6s} {'bal_acc':>8s} {'auc':>6s}")
    rows = {**wf, "blend": report.blend_metrics}
    for name, m in rows.items():
        print(f"{name:10s} {m['brier']:7.4f} {m['accuracy']:6.3f} "
              f"{m['balanced_accuracy']:8.3f} {m['auc']:6.3f}")

    data_info = {
        "tag": args.data_tag,
        "rows": len(result.clean),
        "last_date": result.clean[-1]["date"],
        "file_sha256": data.sha256_file(args.data),
        "canonical_sha256": data.canonical_sha256(result.clean),
        "dvc_md5": _dvc_md5(args.dvc_file),
    }
    run_id, error = tracking.log_training_run(
        report, data_info, run_name=f"evaluate-{args.data_tag}", tracking_uri=args.tracking_uri
    )
    print(f"mlflow run_id={run_id} error={error}")
    return 0 if run_id else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nvda")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-data", help="filter the multi-ticker CSV to one symbol")
    prep.add_argument("--raw", required=True, help="path to the multi-ticker CSV")
    prep.add_argument("--out", required=True, help="path of the single-symbol CSV to write")
    prep.add_argument("--symbol", default="NVDA")
    prep.add_argument("--end", default=None, help="last date to include (YYYY-MM-DD)")
    prep.set_defaults(func=_prepare_data)

    ev = sub.add_parser("evaluate", help="walk-forward evaluation and MLflow run")
    ev.add_argument("--data", default="data/nvda.csv")
    ev.add_argument("--data-tag", default="local", help="data version label, e.g. data-v2")
    ev.add_argument("--dvc-file", default="data/nvda.csv.dvc")
    ev.add_argument("--tracking-uri", default=None)
    ev.set_defaults(func=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
