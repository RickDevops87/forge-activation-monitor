import json
import resource
import sys
import time
from pathlib import Path

import pytest

from forge_activation_monitor.cli import main
from forge_activation_monitor import observation


def record(kind="claude_code", event="event-1", **extra):
    identifiers = {"uuid": event, "sessionId": "lab-session"} if kind == "claude_code" else {
        "record_id": event, "session_id": "lab-session",
    }
    return {
        "schema": f"{kind}.metadata/1", "type": "assistant" if kind == "claude_code" else "response",
        "timestamp": "2026-12-20T10:00:00.123Z", **identifiers, **extra,
    }


@pytest.fixture
def lab(tmp_path):
    config = {
        "deployment": "lab", "session": "lab-session", "state": str(tmp_path / "state"),
        "sources": [{"kind": kind, "id": kind, "path": str(tmp_path / kind), "backfill": True}
                    for kind in ("claude_code", "freellmapi")],
    }

    def feed(kind, *rows):
        with (tmp_path / kind).open("ab") as stream:
            for row in rows:
                stream.write(row if isinstance(row, bytes) else observation.encode(row))

    def run(name, expected=0):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        output = tmp_path / name
        assert main(["observe", "--config", str(path), "--output", str(output), "--once"]) == expected
        return output

    for source in config["sources"]:
        Path(source["path"]).touch()
    return config, feed, run


def items(output, name="observations"):
    return [json.loads(line) for line in (output / f"{name}.jsonl").read_text().splitlines()]


def reasons(output):
    return {row["reason"] for row in items(output, "receipts")}


def test_o01_o02_o03_metadata_and_linkage(lab):
    config, feed, run = lab
    config["shared_request_ids"] = True
    feed("claude_code", record(requestId="request-1", displayed_model="alias"),
         record(event="event-2"), record(event="event-3", timestamp="2026-12-20T10:01:00Z"),
         record(event="event-4", timestamp="2026-12-20T10:02:00Z"),
         record(event="event-5", requestId="cross-session", timestamp="2026-12-20T10:03:00Z"))
    feed("freellmapi", record("freellmapi", request_id="request-1", served_model="reported"),
         record("freellmapi", "event-2", timestamp="2026-12-20T10:01:01Z"),
         record("freellmapi", "event-3", timestamp="2026-12-20T09:59:59Z"),
         record("freellmapi", "event-4", request_id="cross-session", session_id="other",
                timestamp="2026-12-20T10:03:00Z"))
    output = run("export")
    rows = items(output)
    assert [r["correlation"]["status"] for r in rows[:5]] == [
        "exact_link", "ambiguous", "candidate", "unlinked", "unlinked",
    ]
    assert rows[0]["correlation"]["observation_id"] == rows[5]["observation_id"]
    assert rows[0]["model"] == {"displayed": "alias", "configured": None, "requested": None}
    assert rows[0]["coverage"]["model"]["served_reported"] == "unsupported"
    assert rows[5]["model"]["served_reported"] == "reported"
    assert rows[0]["fractional_digits"] == 3
    assert "outside_session" in reasons(output)


def test_o04_o08_bounds_and_privacy(lab, tmp_path, capsys):
    config, feed, run = lab
    config["limits"] = {"record_bytes": 512}
    marker = "SECRET_SENTINEL"
    feed("claude_code", record(prompt=marker, headers={"Authorization": marker},
                               args={marker: marker}, requestId=marker, requested_model=marker),
         record(event=marker), b"{" + marker.encode() + b"\n",
         {"schema": marker}, b"a" * 2000 + b"\n", record(event="event-2"))
    output = run("export")
    assert reasons(output) == {"start_backfill", "invalid_metadata", "malformed_record",
                               "unsupported_record", "oversized_record", "discarded_record_fragment"}
    assert len(items(output)) == 2
    assert items(output)[0]["coverage"]["model"]["requested"] == "withheld"
    for folder in (output, tmp_path / "state"):
        assert folder.stat().st_mode & 0o777 == 0o700
        for file in folder.iterdir():
            assert file.stat().st_mode & 0o777 == 0o600
            assert marker.encode() not in file.read_bytes()
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err


def test_o05_replay_conflict_order(lab):
    _, feed, run = lab
    later = record(requested_model="first")
    feed("claude_code", later, later, record(requested_model="second"),
         record(event="event-2", timestamp="2026-12-20T09:00:00Z"))
    output = run("first")
    assert [r["model"]["requested"] for r in items(output)] == ["first", None]
    assert {"duplicate", "record_conflict"} <= reasons(output)
    feed("claude_code", later)
    output = run("second")
    assert items(output) == []
    assert reasons(output) == {"duplicate"}


def test_o06_partial_rotation_truncation_and_recovery(lab, tmp_path, monkeypatch):
    _, feed, run = lab
    line = observation.encode(record())
    feed("claude_code", line[:20])
    assert "partial_record" in reasons(run("partial"))
    feed("claude_code", line[20:])

    original = observation.seal

    def fail(*args):
        raise OSError("synthetic interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(observation, "seal", fail)
        incomplete = run("failed", expected=2)
    assert observation.seal is original
    assert not (incomplete / "manifest.json").exists()
    recovered = run("recovered", expected=2)
    assert len(items(recovered)) == 1
    assert main(["observe", "--verify", str(recovered)]) == 2
    path = tmp_path / "claude_code"
    path.rename(tmp_path / "rotated")
    feed("claude_code", record(event="replacement"))
    output = run("replacement")
    assert "source_discontinuity" in reasons(output)
    assert items(output)[0]["cursor"]["generation"] == 1
    path.write_bytes(observation.encode(record(event="short")))
    output = run("truncated")
    assert "source_discontinuity" in reasons(output)
    assert items(output)[0]["source_event_id"] == "short"


def test_o07_unavailable_source_and_symlink(lab, tmp_path, monkeypatch):
    _, feed, run = lab
    feed("claude_code", record())
    (tmp_path / "freellmapi").unlink()
    (tmp_path / "freellmapi").symlink_to(tmp_path / "claude_code")
    output = run("export")
    assert len(items(output)) == 1
    assert {"source_id": "freellmapi", "status": "source_unavailable"} in items(output, "coverage")
    original = observation.read_regular

    def denied(path):
        if Path(path).name == "freellmapi":
            raise PermissionError("SECRET_SENTINEL")
        return original(path)

    monkeypatch.setattr(observation, "read_regular", denied)
    output = run("denied")
    assert {"source_id": "freellmapi", "status": "source_unavailable"} in items(output, "coverage")
    assert b"SECRET_SENTINEL" not in (output / "coverage.jsonl").read_bytes()


def test_o09_empty_verify_tamper_and_immutable(lab):
    _, _, run = lab
    output = run("empty")
    assert main(["observe", "--verify", str(output)]) == 0
    manifest = (output / "manifest.json").read_bytes()
    run("empty", expected=2)
    assert (output / "manifest.json").read_bytes() == manifest
    assert {"status": "empty_export"} in items(output, "coverage")
    path = output / "observations.jsonl"
    path.write_bytes(b"{}\n")
    assert main(["observe", "--verify", str(output)]) == 2
    path.unlink()
    assert main(["observe", "--verify", str(output)]) == 2


def test_o10_bounded_window_benchmark(lab, tmp_path):
    config, feed, run = lab
    config["limits"] = {"events": 1000}
    feed("claude_code", *(record(event=f"event-{i}") for i in range(1050)))
    started = time.perf_counter()
    cpu = time.process_time()
    output = run("first")
    elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu
    count = len(items(output))
    disk = sum(p.stat().st_size for folder in (output, tmp_path / "state") for p in folder.iterdir())
    print(f"Python={sys.version.split()[0]} records={count}/1050 elapsed_s={elapsed:.4f} "
          f"cpu_s={cpu:.4f} process_peak_rss_KiB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} "
          f"disk_bytes={disk} latency_ms_per_record={elapsed * 1000 / count:.4f}")
    assert 990 <= count < 1000
    assert any(row["status"] == "window_limit" for row in items(output, "coverage"))
    assert count + len(items(run("resume"))) == 1050


def test_default_end_boundary_skips_existing_and_partial(lab):
    config, feed, run = lab
    config["sources"][0]["backfill"] = False
    line = observation.encode(record())
    feed("claude_code", line[:20])
    assert items(run("start")) == []
    feed("claude_code", line[20:], record(event="fresh"))
    assert [r["source_event_id"] for r in items(run("resume"))] == ["fresh"]


def test_o06_cursor_transaction_rolls_back_with_projection(lab, monkeypatch):
    _, feed, run = lab
    feed("claude_code", record())
    encode = observation.encode

    def fail_after_cursor_update(value):
        if isinstance(value, dict) and "observation_id" in value:
            raise OSError("synthetic transaction interruption")
        return encode(value)

    with monkeypatch.context() as patch:
        patch.setattr(observation, "encode", fail_after_cursor_update)
        assert items(run("interrupted")) == []
    assert len(items(run("retried"))) == 1
    assert items(run("replayed")) == []


def test_o09_keyboard_interrupt_seals_incomplete(lab, monkeypatch):
    _, _, run = lab

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(observation, "scan_batch", interrupt)
    output = run("interrupted", expected=2)
    assert {"status": "interrupted"} in items(output, "coverage")
    assert main(["observe", "--verify", str(output)]) == 2


def test_o10_state_pressure_leaves_work_replayable(lab, tmp_path):
    config, feed, run = lab
    config["limits"] = {"state_bytes": 65536}
    feed("claude_code", *(record(event=f"event-{i}") for i in range(100)))
    output = run("full", expected=2)
    assert {"status": "state_limit", "resume": "committed_cursor"} in items(output, "coverage")
    assert (tmp_path / "state" / "cursor.sqlite").stat().st_size <= 65536
    assert main(["observe", "--verify", str(output)]) == 2


def test_follow_ready_after_end_checkpoint(lab, tmp_path, monkeypatch, capsys):
    config, feed, _ = lab
    config["sources"][0]["backfill"] = False
    feed("claude_code", record(event="old"))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "window"
    polls = 0

    def on_poll(delay):
        nonlocal polls
        polls += 1
        if polls == 1:
            assert "Observation ready (2 active sources)" in capsys.readouterr().err
            feed("claude_code", record(event="fresh"))
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr(observation.time, "sleep", on_poll)
    assert main(["observe", "--follow", "--duration", "2", "--config", str(path),
                 "--output", str(output)]) == 2
    assert [row["source_event_id"] for row in items(output)] == ["fresh"]
