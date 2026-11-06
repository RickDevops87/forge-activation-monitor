"""Finalize hosted event evidence in a new private directory; no network or ML.

Canonical event/report content is deterministic. Run timestamps and receipts record
this particular export. A final manifest seals the event stream, report, and receipt
log; nothing is appended after that seal. Hashes detect changes, not authenticity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .event_monitor import HostedEventMonitor, REPORT_VERSION
from .events import SecurityEvent
from .evidence import EvidenceDir, ExperimentExistsError, utc_now
from .hashing import canonical_json, sha256_bytes, sha256_file


def _write_exclusive(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    path.chmod(0o600)


def write_event_evidence(monitor: HostedEventMonitor, output: str | Path, *,
                         source_sha256: str | None = None) -> Path:
    # Capture once before any file creation; caller mutations cannot change a run
    # halfway through serialization. The monitor itself is single-writer.
    snapshot = monitor.snapshot()
    if not snapshot["events"]:
        raise ValueError("cannot finalize an empty hosted event run")
    if source_sha256 is not None:
        import re

        if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
    output = Path(output)
    try:
        # Exclusive directory ownership also prevents simultaneous exporters from
        # mixing artifacts. Even an existing empty directory is not reused.
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except FileExistsError as exc:
        raise ExperimentExistsError("hosted evidence output already exists; choose a new output path") from exc
    ev = EvidenceDir(output)
    _write_exclusive(ev.receipts, "")
    ev.receipt("hosted_monitor_started", event_count=len(snapshot["events"]))
    stream = "".join(canonical_json(event) + "\n" for event in snapshot["events"])
    _write_exclusive(output / "events.jsonl", stream)
    event_stream_hash = sha256_file(output / "events.jsonl")
    ev.receipt("event_stream_finalized", artifact="events.jsonl", sha256=event_stream_hash,
               ordering="event_id; not execution order")
    ev.write_json("trace_report.json", snapshot)
    report_hash = sha256_bytes(canonical_json(snapshot).encode("utf-8"))
    ev.receipt("hosted_monitor_completed", canonical_report_sha256=report_hash)
    artifacts = {name: sha256_file(output / name)
                 for name in ("events.jsonl", "trace_report.json", "run_receipts.jsonl")}
    manifest: dict[str, Any] = {
        "schema_version": REPORT_VERSION, "state": "finalized", "created_at": utc_now(),
        "monitor": snapshot["monitor"], "event_count": len(snapshot["events"]),
        "trace_ids": [trace["trace_id"] for trace in snapshot["traces"]],
        "event_hashes": snapshot["event_hashes"],
        "source_sha256": source_sha256,
        "canonical_report_sha256": report_hash,
        "artifact_sha256": artifacts,
        "limitations": snapshot["limitations"],
        "integrity_scope": "Hashes seal artifacts, not producer authenticity; manifest is not signed.",
    }
    # Do not use write_json here: its additional receipt would invalidate the
    # receipt-stream hash just finalized above. This manifest is the completion marker.
    _write_exclusive(output / "event_manifest.json", canonical_json(manifest) + "\n")
    return output


def monitor_event_file(events_path: str | Path, output: str | Path) -> Path:
    """Read a synthetic/application-exported JSONL batch, validate, correlate, seal.

    Imported events receive no authentication attestations and no automatic policy
    validation. The exact input bytes are hashed; content is never silently redacted.
    """
    data = Path(events_path).read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("event input must be UTF-8 JSONL") from exc
    monitor = HostedEventMonitor()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            monitor.ingest(SecurityEvent.from_json(line))
        except (ValueError, TypeError) as exc:
            # No untrusted payload, raw JSON, path, credential, or exception value
            # is interpolated into ingestion error messages.
            raise ValueError(f"invalid or conflicting event at line {lineno}") from exc
    return write_event_evidence(monitor, output, source_sha256=sha256_bytes(data))
