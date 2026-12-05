import hashlib
import json
import math
from pathlib import Path

import pytest

from nvda import data

GOOD = [
    {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0,
     "volume": 200000000},
    {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0,
     "volume": 210000000},
    {"date": "2025-03-07", "open": 123.0, "high": 126.0, "low": 122.0, "close": 125.0,
     "volume": 230000000},
]


def _with(index, **changes):
    bars = [dict(b) for b in GOOD]
    bars[index].update(changes)
    return bars


def _codes(result):
    return [f["code"] for f in result.failures]


def test_clean_data_passes_unchanged():
    result = data.validate_bars(GOOD)
    assert result.ok
    assert result.clean == GOOD
    assert not result.reordered


@pytest.mark.parametrize(
    "bars, code",
    [
        (_with(1, close=None), data.MISSING_FIELD),
        (_with(1, close="abc"), data.NON_NUMERIC),
        (_with(1, close=float("nan")), data.NON_FINITE),
        (_with(1, close=float("inf")), data.NON_FINITE),
        (_with(1, open=0.0, low=0.0), data.NON_POSITIVE_PRICE),
        (_with(1, close=-5.0), data.NON_POSITIVE_PRICE),
        (_with(1, high=100.0), data.OHLC_INCONSISTENT),
        (_with(1, low=130.0), data.OHLC_INCONSISTENT),
        (_with(1, volume=-1), data.BAD_VOLUME),
        (_with(1, volume=1.5), data.BAD_VOLUME),
        (_with(1, date="2025-13-40"), data.BAD_DATE),
        (_with(1, date="03/06/2025"), data.BAD_DATE),
        (_with(1, date=None), data.BAD_DATE),
    ],
)
def test_each_malformed_row_type_is_rejected_and_others_survive(bars, code):
    result = data.validate_bars(bars)
    assert _codes(result) == [code]
    assert len(result.clean) == 2


def test_missing_field_is_rejected():
    bars = [dict(b) for b in GOOD]
    del bars[1]["volume"]
    result = data.validate_bars(bars)
    assert _codes(result) == [data.MISSING_FIELD]


def test_boolean_is_not_accepted_as_a_number():
    result = data.validate_bars(_with(1, volume=True))
    assert _codes(result) == [data.NON_NUMERIC]


def test_duplicate_dates_drop_every_copy():
    bars = GOOD + [dict(GOOD[1], close=121.0)]
    result = data.validate_bars(bars)
    assert _codes(result) == [data.DUPLICATE_DATE, data.DUPLICATE_DATE]
    assert [b["date"] for b in result.clean] == ["2025-03-05", "2025-03-07"]


def test_unsorted_input_is_sorted_and_flagged():
    result = data.validate_bars(list(reversed(GOOD)))
    assert result.ok
    assert result.reordered
    assert [b["date"] for b in result.clean] == ["2025-03-05", "2025-03-06", "2025-03-07"]


def test_integral_float_volume_is_accepted():
    assert data.validate_bars(_with(1, volume=210000000.0)).ok


def test_non_dict_rows_do_not_crash():
    result = data.validate_bars([GOOD[0], None, "oops"])
    assert _codes(result) == [data.BAD_DATE, data.BAD_DATE]
    assert len(result.clean) == 1


def test_canonical_hash_matches_the_reference_serialization():
    expected = hashlib.sha256(
        json.dumps(GOOD, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                   allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert data.canonical_sha256(GOOD) == expected
    assert len(expected) == 64 and expected == expected.lower()


def test_canonical_hash_ignores_input_order_and_key_order():
    shuffled = [dict(reversed(list(b.items()))) for b in reversed(GOOD)]
    assert data.canonical_sha256(shuffled) == data.canonical_sha256(GOOD)


def test_canonical_hash_changes_when_data_changes():
    assert data.canonical_sha256(_with(1, close=124.0)) != data.canonical_sha256(GOOD)


def test_canonical_hash_refuses_nan():
    with pytest.raises(ValueError):
        data.canonical_sha256(_with(1, close=math.nan))


def test_extract_symbol_filters_sorts_and_drops_name(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "date,open,high,low,close,volume,Name\n"
        "2013-02-11,12.47,12.63,12.35,12.51,10207599,NVDA\n"
        "2013-02-08,12.37,12.46,12.29,12.37,7677336,NVDA\n"
        "2013-02-08,15.07,15.12,14.63,14.75,8407500,AAL\n"
        "2013-02-12,12.50,12.70,12.40,12.60,9000000,NVDA\n"
    )
    out = tmp_path / "nvda.csv"
    assert data.extract_symbol(raw, out) == 3
    assert out.read_text().splitlines()[0] == "date,open,high,low,close,volume"
    bars = data.load_bars_csv(out)
    assert [b["date"] for b in bars] == ["2013-02-08", "2013-02-11", "2013-02-12"]
    assert data.validate_bars(bars).ok


def test_extract_symbol_end_date_is_inclusive(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(
        "date,open,high,low,close,volume,Name\n"
        "2013-02-08,12.37,12.46,12.29,12.37,7677336,NVDA\n"
        "2013-02-11,12.47,12.63,12.35,12.51,10207599,NVDA\n"
    )
    out = tmp_path / "nvda.csv"
    assert data.extract_symbol(raw, out, end_date="2013-02-08") == 1


def test_extract_symbol_unknown_symbol_raises(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("date,open,high,low,close,volume,Name\n2013-02-08,1,2,1,2,5,AAL\n")
    with pytest.raises(ValueError):
        data.extract_symbol(raw, tmp_path / "out.csv")


def test_load_bars_csv_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("date,open,close\n2013-02-08,1,2\n")
    with pytest.raises(ValueError):
        data.load_bars_csv(bad)


REAL = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"


@pytest.mark.skipif(not REAL.exists(), reason="data/nvda.csv not pulled (run dvc pull)")
def test_real_dataset_is_clean_and_chronological():
    result = data.validate_bars(data.load_bars_csv(REAL))
    assert result.ok, result.failures[:3]
    assert len(result.clean) >= 1000
    assert not result.reordered
