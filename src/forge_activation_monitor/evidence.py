"""Evidence directory management: unique, non-overwriting, hashed, append-only receipts."""

from __future__ import annotations

import csv
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hashing import sha256_file


class ExperimentExistsError(FileExistsError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


class EvidenceDir:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.exists() and any(self.path.iterdir()):
            raise ExperimentExistsError(
                f"{self.path} already exists and is not empty; refusing to overwrite a previous experiment. "
                "Choose a new --output path.")
        self.path.mkdir(parents=True, exist_ok=True)
        os.chmod(self.path, 0o700)
        self.receipts = self.path / "run_receipts.jsonl"

    def write_json(self, name: str, obj: Any) -> Path:
        p = self.path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise ExperimentExistsError(f"refusing to overwrite {p}")
        with open(p, "x", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, default=str)
            f.write("\n")
        os.chmod(p, 0o600)
        self.receipt("artifact_written", artifact=name, sha256=sha256_file(p))
        return p

    def write_csv(self, name: str, rows: list[dict[str, Any]]) -> Path:
        p = self.path / name
        with open(p, "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            w.writeheader()
            w.writerows(rows)
        os.chmod(p, 0o600)
        self.receipt("artifact_written", artifact=name, sha256=sha256_file(p))
        return p

    def append_jsonl(self, name: str, obj: Any) -> None:
        with open(self.path / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, sort_keys=True, default=str) + "\n")

    def receipt(self, event: str, **fields: Any) -> None:
        self.append_jsonl(self.receipts.name, {"timestamp": utc_now(), "event": event, **fields})
