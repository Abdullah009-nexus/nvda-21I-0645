"""Read-only submission checker (standard library only).

Usage: python scripts/check_submission.py
Prints PASS or FAIL per check and exits non-zero if any check fails.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PATHS = [
    "README.md", "PLAN.md", "DECISIONS.md", "challenge.md", "compose.yaml", ".env.example",
    "Dockerfile", "src", "tests", ".github/workflows", "monitoring", "evidence",
    "prompts.jsonl", "submission.json",
]
SUBMISSION_KEYS = [
    "challenge_path", "roll_no", "repo_url", "plan_path", "compose_path", "test_command",
    "train_command", "evidence_path", "prompt_log_path", "model_manifest_path",
    "ci_workflow_path",
]
PROMPT_KEYS = [
    "id", "timestamp_utc", "tool", "task", "prompt", "response", "parent_id", "decision",
    "verification", "evidence_ref",
]
PATH_KEYS = ["challenge_path", "plan_path", "compose_path", "evidence_path",
             "prompt_log_path", "model_manifest_path", "ci_workflow_path"]
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
             "dvc-store", "mlruns", "models"}
# Patterns are built from pieces so this file does not match itself.
WEBHOOK = re.compile(r"hooks\.slack" r"\.com/services/[A-Za-z0-9/_-]+")
FORBIDDEN_WORDS = re.compile("Cla" "ude|Anthr" "opic", re.IGNORECASE)
SELF = Path(__file__).resolve()

failures = 0


def report(ok: bool, name: str, detail: str = "") -> None:
    global failures
    if not ok:
        failures += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def check_paths() -> None:
    for rel in REQUIRED_PATHS:
        p = ROOT / rel
        ok = p.exists() and (not p.is_dir() or any(p.iterdir()))
        report(ok, f"exists: {rel}")
    dvc_files = list(ROOT.glob("**/*.dvc")) + [ROOT / "dvc.yaml"]
    has_dvc = (ROOT / ".dvc").is_dir() and any(f.exists() for f in dvc_files)
    report(has_dvc, "DVC files (.dvc/ and *.dvc or dvc.yaml)")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def check_submission() -> None:
    data, err = read_json(ROOT / "submission.json")
    report(isinstance(data, dict), "submission.json parses", err or "")
    if not isinstance(data, dict):
        return
    missing = [k for k in SUBMISSION_KEYS if not str(data.get(k, "")).strip()]
    report(not missing, "submission.json required keys", ", ".join(missing))
    absent = [data[k] for k in PATH_KEYS if data.get(k) and not (ROOT / data[k]).exists()]
    report(not absent, "submission.json paths exist", ", ".join(absent))
    placeholders = [k for k, v in data.items() if v == "TO_BE_FILLED_AT_SUBMISSION"]
    report(not placeholders, "submission.json has no placeholders", ", ".join(placeholders))


def check_prompts() -> None:
    path = ROOT / "prompts.jsonl"
    if not path.exists():
        report(False, "prompts.jsonl lines parse")
        return
    problems = []
    count = 0
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        count += 1
        try:
            obj = json.loads(line)
        except ValueError:
            problems.append(f"line {n}: not JSON")
            continue
        missing = [k for k in PROMPT_KEYS if k not in obj]
        if missing:
            problems.append(f"line {n}: missing {','.join(missing)}")
        elif obj["tool"] != "AI coding assistant":
            problems.append(f"line {n}: tool label")
    report(count > 0 and not problems, f"prompts.jsonl: {count} lines parse with required keys",
           "; ".join(problems[:5]))


def git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                             check=True)
        return out.stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def check_env_not_tracked() -> None:
    tracked = git("ls-files")
    if tracked is None:
        report(False, ".env is not tracked by git", "git ls-files failed")
        return
    bad = [f for f in tracked.splitlines()
           if Path(f).name == ".env" or (Path(f).name.startswith(".env.")
                                         and Path(f).name not in (".env.example",
                                                                  ".env.mock.example"))]
    report(not bad, ".env files are not tracked by git", ", ".join(bad))


def scan_files() -> None:
    hooks, words = [], []
    # only what would be committed: tracked plus untracked-but-not-ignored files
    listed = git("ls-files", "--cached", "--others", "--exclude-standard")
    candidates = ([ROOT / f for f in listed.splitlines()] if listed is not None
                  else list(ROOT.rglob("*")))
    for p in candidates:
        if not p.is_file() or p == SELF or SKIP_DIRS & set(p.relative_to(ROOT).parts):
            continue
        if p.name == ".env" or (p.name.startswith(".env.")
                                and p.name not in (".env.example", ".env.mock.example")):
            continue  # private files are never opened
        if p.stat().st_size > 5_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if WEBHOOK.search(text):
            hooks.append(rel)
        if FORBIDDEN_WORDS.search(text):
            words.append(rel)
    report(not hooks, "no Slack webhook URL in files", ", ".join(hooks))
    report(not words, "no forbidden attribution words in files", ", ".join(words))


def main() -> int:
    check_paths()
    check_submission()
    check_prompts()
    check_env_not_tracked()
    scan_files()
    print("\nRESULT: " + ("all checks passed" if not failures else f"{failures} check(s) failed"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
