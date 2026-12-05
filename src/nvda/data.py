"""Data loading, validation and hashing for NVDA daily bars.

Invalid rows are dropped and reported. Nothing is repaired or fabricated.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

# Failure codes reported by validate_bars.
BAD_DATE = "BAD_DATE"
DUPLICATE_DATE = "DUPLICATE_DATE"
MISSING_FIELD = "MISSING_FIELD"
NON_NUMERIC = "NON_NUMERIC"
NON_FINITE = "NON_FINITE"
NON_POSITIVE_PRICE = "NON_POSITIVE_PRICE"
OHLC_INCONSISTENT = "OHLC_INCONSISTENT"
BAD_VOLUME = "BAD_VOLUME"


@dataclass
class ValidationResult:
    """Clean bars (ascending by date) plus one failure record per rejected row."""

    clean: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    reordered: bool = False

    @property
    def ok(self) -> bool:
        return not self.failures


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value).isoformat() if len(value) == 10 else None
    except ValueError:
        return None


def _check_row(row: dict[str, Any]) -> tuple[str, str] | None:
    """Return (code, message) for the first problem found in a row, else None."""
    for key in COLUMNS[1:]:
        if key not in row or row[key] is None:
            return MISSING_FIELD, f"{key} is missing or null"
    for key in COLUMNS[1:]:
        if not _is_number(row[key]):
            return NON_NUMERIC, f"{key} is not a number"
        if not math.isfinite(row[key]):
            return NON_FINITE, f"{key} is not finite"
    o, h, low, c = (row[k] for k in PRICE_COLUMNS)
    if min(o, h, low, c) <= 0:
        return NON_POSITIVE_PRICE, "prices must be positive"
    if not (low <= o <= h and low <= c <= h):
        return OHLC_INCONSISTENT, "open/close must lie within [low, high]"
    volume = row["volume"]
    if volume < 0 or volume != int(volume):
        return BAD_VOLUME, "volume must be a nonnegative integer"
    return None


def validate_bars(bars: list[dict[str, Any]]) -> ValidationResult:
    """Validate raw bars. Duplicate dates are ambiguous, so every copy is dropped."""
    result = ValidationResult()
    parsed: list[tuple[int, str, dict[str, Any]]] = []
    for index, row in enumerate(bars):
        iso = _parse_date(row.get("date")) if isinstance(row, dict) else None
        if iso is None:
            raw = row.get("date") if isinstance(row, dict) else None
            result.failures.append(
                {"index": index, "date": raw, "code": BAD_DATE, "message": "invalid ISO date"}
            )
            continue
        parsed.append((index, iso, row))

    counts: dict[str, int] = {}
    for _, iso, _ in parsed:
        counts[iso] = counts.get(iso, 0) + 1

    kept: list[dict[str, Any]] = []
    for index, iso, row in parsed:
        if counts[iso] > 1:
            result.failures.append(
                {"index": index, "date": iso, "code": DUPLICATE_DATE,
                 "message": "date appears more than once"}
            )
            continue
        problem = _check_row(row)
        if problem is not None:
            result.failures.append(
                {"index": index, "date": iso, "code": problem[0], "message": problem[1]}
            )
            continue
        kept.append({"date": iso, **{k: row[k] for k in COLUMNS[1:]}})

    dates = [b["date"] for b in kept]
    result.reordered = dates != sorted(dates)
    result.clean = sorted(kept, key=lambda b: b["date"])
    return result


def canonical_json(bars: list[dict[str, Any]]) -> str:
    """Reference serialization of the instructor contract (sorted by date, stable)."""
    ordered = sorted(bars, key=lambda b: b["date"])
    return json.dumps(
        ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_sha256(bars: list[dict[str, Any]]) -> str:
    """SHA-256 of the canonical input snapshot. Raises ValueError if not serializable."""
    return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bars_from_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a bars DataFrame to the list-of-dicts form used by validation."""
    rows = frame[COLUMNS].to_dict(orient="records")
    for row in rows:
        row["volume"] = int(row["volume"])
        for key in PRICE_COLUMNS:
            row[key] = float(row[key])
    return rows


def frame_from_bars(bars: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(bars, columns=COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def load_bars_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read a development CSV into raw bar dicts (validation happens separately)."""
    frame = pd.read_csv(path, dtype={"date": str})
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return bars_from_frame(frame)


def extract_symbol(
    raw_path: str | Path,
    out_path: str | Path,
    symbol: str = "NVDA",
    end_date: str | None = None,
) -> int:
    """Filter a multi-ticker CSV to one symbol and write the six required columns.

    end_date (inclusive) is used to build the earlier snapshot for data versioning.
    Returns the number of rows written.
    """
    frame = pd.read_csv(raw_path, dtype={"date": str})
    if "Name" not in frame.columns:
        raise ValueError("raw CSV has no 'Name' column to filter on")
    frame = frame[frame["Name"] == symbol]
    if end_date is not None:
        frame = frame[frame["date"] <= end_date]
    if frame.empty:
        raise ValueError(f"no rows found for symbol {symbol!r}")
    frame = frame[COLUMNS].sort_values("date", kind="stable").reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, lineterminator="\n")
    return len(frame)
