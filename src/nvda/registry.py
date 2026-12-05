"""File-based model registry with an atomic current pointer and fallback.

models/
  nvda-v1/model.joblib, manifest.json
  current.json          {"version", "previous", "promoted_at_utc"}
  promotions.jsonl      append-only audit trail of PROMOTE and REJECT decisions
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from nvda.data import sha256_file
from nvda.model import ServingModel

MODEL_FILE = "model.joblib"
MANIFEST_FILE = "manifest.json"
_VERSION_RE = re.compile(r"^nvda-v(\d+)$")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Loaded:
    """A verified model that is ready to serve."""

    model: ServingModel
    manifest: dict[str, Any]
    version: str
    fell_back: bool = False


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pointer_path = self.root / "current.json"
        self.audit_path = self.root / "promotions.jsonl"

    # ---------------------------------------------------------------- versions
    def versions(self) -> list[str]:
        found = [p.name for p in self.root.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
        return sorted(found, key=lambda v: int(_VERSION_RE.match(v).group(1)))

    def next_version(self) -> str:
        """Next free name, counting rejected candidates so a name is never reused."""
        numbers = [int(_VERSION_RE.match(v).group(1)) for v in self.versions()]
        for entry in self.audit_entries():
            match = _VERSION_RE.match(str(entry.get("candidate_version", "")))
            if match:
                numbers.append(int(match.group(1)))
        return f"nvda-v{max(numbers, default=0) + 1}"

    # ------------------------------------------------------------------ writes
    def register(self, version: str, model: ServingModel, manifest: dict[str, Any]) -> dict:
        """Store the model file and manifest. Registering does not make it serve."""
        target = self.root / version
        if target.exists():
            raise FileExistsError(f"{version} already exists")
        staging = Path(tempfile.mkdtemp(dir=self.root, prefix=".staging-"))
        try:
            model_path = staging / MODEL_FILE
            joblib.dump(model, model_path)
            full = {
                **manifest,
                "version": version,
                "model_file": f"{version}/{MODEL_FILE}",
                "model_sha256": sha256_file(model_path),
                "registered_at_utc": utc_now(),
            }
            (staging / MANIFEST_FILE).write_text(
                json.dumps(full, indent=2, sort_keys=True, default=str), encoding="utf-8"
            )
            os.replace(staging, target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return full

    def _write_pointer(self, payload: dict[str, Any]) -> None:
        tmp = self.pointer_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.pointer_path)  # atomic: readers see old or new, never partial

    def promote(self, version: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a registered version the serving model; keep the old one as fallback."""
        if version not in self.versions():
            raise FileNotFoundError(f"{version} is not registered")
        old = self.current_pointer()
        pointer = {
            "version": version,
            "previous": old["version"] if old else None,
            "promoted_at_utc": utc_now(),
        }
        self._write_pointer(pointer)
        self._audit({"action": "PROMOTE", "candidate_version": version,
                     "previous_version": pointer["previous"], **(details or {})})
        return pointer

    def record_rejection(self, version: str, details: dict[str, Any]) -> None:
        old = self.current_pointer()
        self._audit({"action": "REJECT", "candidate_version": version,
                     "serving_version": old["version"] if old else None, **details})

    def _audit(self, entry: dict[str, Any]) -> None:
        line = json.dumps({"timestamp_utc": utc_now(), **entry}, sort_keys=True, default=str)
        with open(self.audit_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    # ------------------------------------------------------------------- reads
    def audit_entries(self) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = self.audit_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def current_pointer(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def manifest(self, version: str) -> dict[str, Any] | None:
        try:
            return json.loads((self.root / version / MANIFEST_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def load(self, version: str) -> Loaded | None:
        """Load a version only if its file hash matches the manifest and it unpickles."""
        manifest = self.manifest(version)
        model_path = self.root / version / MODEL_FILE
        if manifest is None or not model_path.exists():
            return None
        if sha256_file(model_path) != manifest.get("model_sha256"):
            return None
        try:
            model = joblib.load(model_path)
        except Exception:  # noqa: BLE001 - a corrupt artifact must trigger fallback
            return None
        if not isinstance(model, ServingModel):
            return None
        return Loaded(model=model, manifest=manifest, version=version)

    def load_current(self) -> Loaded | None:
        """The serving model, or the previous one if current is missing or corrupt."""
        pointer = self.current_pointer()
        if pointer is None:
            return None
        loaded = self.load(pointer["version"])
        if loaded is not None:
            return loaded
        if pointer.get("previous"):
            fallback = self.load(pointer["previous"])
            if fallback is not None:
                fallback.fell_back = True
                return fallback
        return None

    def export_manifest(self, version: str, path: str | Path) -> None:
        """Copy a version's manifest to a path (used for the submission evidence)."""
        manifest = self.manifest(version)
        if manifest is None:
            raise FileNotFoundError(f"no manifest for {version}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
