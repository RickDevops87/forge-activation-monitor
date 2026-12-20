"""Bounded readers for explicitly selected, local metadata feeds."""

import json
import os
import re
import stat
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

KINDS = {"claude_code", "freellmapi"}
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.(\d{1,6}))?(?:Z|[+-]\d\d:\d\d)")
FILTER = re.compile(r"secret|token|password|credential|bearer|api[-_]?key|sk[-_]", re.I)


def identifier(value):
    if (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}", value)
        and not FILTER.search(value)
    ):
        return value
    return None


@contextmanager
def open_absolute(path, flags=os.O_RDONLY, mode=0o600):
    """Pin every parent directory and refuse symlinks, including the leaf."""
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("absolute path required")
    parent = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, mode, dir_fd=parent)
        try:
            yield fd
        finally:
            os.close(fd)
    finally:
        os.close(parent)


@contextmanager
def read_regular(path):
    with open_absolute(path) as fd:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("regular source required")
        with os.fdopen(os.dup(fd), "rb") as stream:
            yield stream


def project(kind, line):
    """Accept only the documented metadata feed version for each producer."""
    try:
        row = json.loads(line)
    except (ValueError, RecursionError):
        return None, "malformed_record"
    if not isinstance(row, dict) or row.get("schema") != f"{kind}.metadata/1":
        return None, "unsupported_record"
    event = row.get("type")
    allowed = ("user", "assistant", "tool_request", "tool_result") if kind == "claude_code" else ("request", "response")
    if event not in allowed:
        return None, "unsupported_record"
    event_id = identifier(row.get("uuid" if kind == "claude_code" else "record_id"))
    session = identifier(row.get("sessionId" if kind == "claude_code" else "session_id"))
    timestamp = row.get("timestamp")
    match = TIMESTAMP.fullmatch(timestamp) if isinstance(timestamp, str) and len(timestamp) <= 32 else None
    if not (event_id and session and match):
        return None, "invalid_metadata"
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None, "invalid_metadata"

    model_fields = {
        "claude_code": {"displayed": "displayed_model", "configured": "configured_model", "requested": "requested_model"},
        "freellmapi": {"requested": "requested_model", "served_reported": "served_model"},
    }[kind]
    model = {name: identifier(row.get(key)) for name, key in model_fields.items()}
    coverage = {name: "unsupported" for name in ("displayed", "configured", "requested", "served_reported")}
    for name, key in model_fields.items():
        coverage[name] = "available" if model[name] else "withheld" if key in row else "missing"
    status = row.get("status")
    return {
        "source_event_id": event_id,
        "source_session_id": session,
        "source_time": timestamp,
        "fractional_digits": len(match[1] or ""),
        "event_type": event,
        "request_id": identifier(row.get("requestId" if kind == "claude_code" else "request_id")),
        "provider_reported": identifier(row.get("provider")) if kind == "freellmapi" else None,
        "reported_status": status if status in ("ok", "error", "denied") else None,
        "model": model,
        "coverage": {"model": coverage, "content": "withheld", "execution": "not_observed"},
    }, None
