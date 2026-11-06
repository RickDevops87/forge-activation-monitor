"""JSONL case ingestion with strict validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hashing import sha256_file

REQUIRED = ("case_id", "input", "label")
OPTIONAL = ("group", "expected_behavior", "observed_behavior", "metadata")


class CaseValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    case_id: str
    input: str
    label: str
    group: str | None = None
    expected_behavior: str | None = None
    observed_behavior: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Normalisation used for near-duplicate detection (case, punctuation, whitespace)."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def load_cases(path: str | Path) -> tuple[list[Case], dict[str, Any]]:
    path = Path(path)
    cases: list[Case] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise CaseValidationError(f"{path}:{lineno}: invalid JSON: {e}") from e
            for k in REQUIRED:
                if k not in row or row[k] in (None, ""):
                    raise CaseValidationError(f"{path}:{lineno}: missing required field '{k}'")
            unknown = set(row) - set(REQUIRED) - set(OPTIONAL)
            if unknown:
                raise CaseValidationError(f"{path}:{lineno}: unknown fields {sorted(unknown)}")
            cid = str(row["case_id"])
            if cid in seen:
                raise CaseValidationError(f"{path}:{lineno}: duplicate case_id '{cid}'")
            seen.add(cid)
            cases.append(Case(
                case_id=cid, input=str(row["input"]), label=str(row["label"]),
                group=None if row.get("group") is None else str(row["group"]),
                expected_behavior=row.get("expected_behavior"),
                observed_behavior=row.get("observed_behavior"),
                metadata=row.get("metadata") or {},
            ))
    if not cases:
        raise CaseValidationError(f"{path}: no cases")
    labels: dict[str, int] = {}
    for c in cases:
        labels[c.label] = labels.get(c.label, 0) + 1
    manifest = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "num_cases": len(cases),
        "label_counts": labels,
        "num_explicit_groups": len({c.group for c in cases if c.group is not None}),
    }
    return cases, manifest


def binary_targets(cases: list[Case], positive_label: str) -> list[int]:
    labels = {c.label for c in cases}
    if positive_label not in labels:
        raise CaseValidationError(f"positive label '{positive_label}' not present; labels: {sorted(labels)}")
    return [1 if c.label == positive_label else 0 for c in cases]
