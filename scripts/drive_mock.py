"""Release events on the mock market API at a steady pace, with optional scenarios.

Example:
  python scripts/drive_mock.py --events 60 --interval 3 \
      --scenario 8:null_close --scenario 20:vol_shift:5
"""
from __future__ import annotations

import argparse
import time

import requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8001")
    ap.add_argument("--events", type=int, default=30)
    ap.add_argument("--interval", type=float, default=3.0, help="seconds between events")
    ap.add_argument("--scenario", action="append", default=[],
                    help="EVENT_NUMBER:SCENARIO, e.g. 8:null_close or 20:vol_shift:5")
    args = ap.parse_args()
    plan: dict[int, str] = {}
    for item in args.scenario:
        number, _, name = item.partition(":")
        plan[int(number)] = name
    for n in range(1, args.events + 1):
        body = {"scenario": plan.get(n)}
        r = requests.post(f"{args.base}/_mock/advance", json=body, timeout=10)
        r.raise_for_status()
        sess = r.json()
        print(f"event {n:>3} phase={sess['phase']} as_of={sess['as_of']} "
              f"id={sess['event_id']} scenario={plan.get(n)}", flush=True)
        if sess["phase"] == "FINISHED":
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
