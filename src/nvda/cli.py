"""Command line entry point: python -m nvda.cli <command>."""
from __future__ import annotations

import argparse
import sys

from nvda import data


def _prepare_data(args: argparse.Namespace) -> int:
    rows = data.extract_symbol(args.raw, args.out, symbol=args.symbol, end_date=args.end)
    result = data.validate_bars(data.load_bars_csv(args.out))
    print(f"wrote {rows} rows to {args.out}; validation failures: {len(result.failures)}")
    print(f"file sha256: {data.sha256_file(args.out)}")
    return 0 if result.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nvda")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-data", help="filter the multi-ticker CSV to one symbol")
    prep.add_argument("--raw", required=True, help="path to the multi-ticker CSV")
    prep.add_argument("--out", required=True, help="path of the single-symbol CSV to write")
    prep.add_argument("--symbol", default="NVDA")
    prep.add_argument("--end", default=None, help="last date to include (YYYY-MM-DD)")
    prep.set_defaults(func=_prepare_data)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
