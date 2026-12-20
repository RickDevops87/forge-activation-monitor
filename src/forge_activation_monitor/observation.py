"""Collect and seal bounded, metadata-only observations."""

from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
import os
import sqlite3
import stat
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from .observation_sources import KINDS, identifier, open_absolute, project, read_regular

VERSION = "forge.observation/1"
ARTIFACTS = ("observations.jsonl", "coverage.jsonl", "receipts.jsonl")
LIMITS = {
    "record_bytes": (16384, 65536),
    "events": (1000, 10000),
    "batch": (32, 128),
    "state_bytes": (8 << 20, 64 << 20),
    "retention_seconds": (86400, 30 * 86400),
    "duration_seconds": (60, 3600),
}


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def config_from(path):
    with read_regular(path) as stream:
        data = stream.read(16385)
    if len(data) > 16384:
        raise ValueError("config too large")
    config = json.loads(data)
    if not isinstance(config, dict) or set(config) - {
        "deployment", "session", "state", "sources", "limits", "shared_request_ids",
    }:
        raise ValueError("invalid configuration")
    for key in ("deployment", "session"):
        if not identifier(config.get(key)):
            raise ValueError("invalid namespace")
    limits = config.setdefault("limits", {})
    if not isinstance(limits, dict) or set(limits) - LIMITS.keys():
        raise ValueError("invalid limits")
    for key, (default, maximum) in LIMITS.items():
        value = limits.setdefault(key, default)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("invalid limit")
    if limits["state_bytes"] < 65536:
        raise ValueError("state limit too small")
    if type(config.setdefault("shared_request_ids", False)) is not bool:
        raise ValueError("invalid shared request ID setting")
    sources = config.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= 8:
        raise ValueError("invalid source list")
    seen = set()
    for source in sources:
        if not isinstance(source, dict) or set(source) - {"id", "kind", "path", "backfill"}:
            raise ValueError("invalid source")
        source_id = identifier(source.get("id"))
        if not source_id or source_id in seen or source.get("kind") not in KINDS:
            raise ValueError("invalid source identity")
        seen.add(source_id)
        if type(source.setdefault("backfill", False)) is not bool or not safe_path(source.get("path")):
            raise ValueError("invalid source selection")
    if not safe_path(config.get("state")):
        raise ValueError("invalid state selection")
    return config


def safe_path(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 4096 or "\0" in value:
        return False
    path = Path(value)
    return path.is_absolute() and ".." not in path.parts and bool(path.name)


def private_dir(stack, path, *, new=False):
    path = Path(path)
    if not safe_path(str(path)):
        raise ValueError("invalid directory")
    # Open the parent by descriptor, including when the parent is the root.
    if path.parent == Path("/"):
        parent = os.open("/", os.O_DIRECTORY)
        stack.callback(os.close, parent)
    else:
        parent = stack.enter_context(open_absolute(path.parent, os.O_RDONLY | os.O_DIRECTORY))
    try:
        os.mkdir(path.name, 0o700, dir_fd=parent)
    except FileExistsError:
        if new:
            raise
    fd = os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    stack.callback(os.close, fd)
    metadata = os.fstat(fd)
    if metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) != 0o700:
        raise OSError("private directory required")
    return fd


def write_artifact(fd, name, data):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def open_state(stack, config, fingerprint):
    import fcntl

    fd = private_dir(stack, config["state"])
    # The directory is private and pinned. Never follow pre-existing database sidecars.
    lock = os.open("writer.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=fd)
    stack.callback(os.close, lock)
    if not stat.S_ISREG(os.fstat(lock).st_mode):
        raise OSError("invalid writer lock")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in os.listdir(fd):
        if name not in {"writer.lock", "cursor.sqlite", "cursor.sqlite-journal"}:
            raise OSError("unexpected state file")
        meta = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_uid != os.getuid() or stat.S_IMODE(meta.st_mode) != 0o600:
            raise OSError("unsafe state file")
    database = os.open("cursor.sqlite", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    os.close(database)
    db = sqlite3.connect(f"/proc/self/fd/{fd}/cursor.sqlite")
    stack.callback(db.close)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA secure_delete=ON")
    cap = config["limits"]["state_bytes"]
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    pages = db.execute(f"PRAGMA max_page_count={cap // page_size}").fetchone()[0]
    if pages * page_size > cap:
        raise ValueError("state exceeds configured limit")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS settings (fingerprint TEXT);
        CREATE TABLE IF NOT EXISTS cursor (
            source TEXT PRIMARY KEY, device INTEGER, inode INTEGER, position INTEGER,
            generation INTEGER, skipping INTEGER, anchor BLOB
        );
        CREATE TABLE IF NOT EXISTS pending (kind TEXT, payload BLOB);
        CREATE TABLE IF NOT EXISTS seen (
            source TEXT, session TEXT, event TEXT, payload BLOB, received REAL,
            PRIMARY KEY (source, session, event)
        );
    """)
    with db:
        previous = db.execute("SELECT fingerprint FROM settings").fetchone()
        if previous is None:
            db.execute("INSERT INTO settings VALUES (?)", (fingerprint,))
        elif previous[0] != fingerprint:
            raise ValueError("state belongs to a different configuration")
        cutoff = time.time() - config["limits"]["retention_seconds"]
        expired = db.execute("DELETE FROM seen WHERE received < ?", (cutoff,)).rowcount
    return db, expired


def scan_batch(db, config, source, remaining, deadline):
    """Return committed projections and receipts. Only the current source is read."""
    source_id = source["id"]
    max_bytes = config["limits"]["record_bytes"]
    records, receipts = [], []

    def receipt(reason, **metadata):
        receipts.append({"source_id": source_id, "reason": reason, "at": now(), **metadata})

    with read_regular(source["path"]) as stream, db:
        meta = os.fstat(stream.fileno())
        identity = (meta.st_dev, meta.st_ino)
        saved = db.execute(
            "SELECT device,inode,position,generation,skipping,anchor FROM cursor WHERE source=?",
            (source_id,),
        ).fetchone()

        def anchor(position):
            stream.seek(max(0, position - 128))
            return hashlib.sha256(stream.read(min(128, position))).digest()

        generation, skipping = 0, 0
        if saved is None:
            position = 0 if source["backfill"] else meta.st_size
            if position:
                stream.seek(position - 1)
                skipping = int(stream.read(1) != b"\n")
            receipt("start_backfill" if source["backfill"] else "start_at_end", position=position)
        else:
            device, inode, position, generation, skipping, previous_anchor = saved
            if (device, inode) != identity or meta.st_size < position or anchor(position) != previous_anchor:
                receipt("source_discontinuity", generation=generation, position=position)
                generation += 1
                position, skipping = 0, 0
        stream.seek(position)
        partial = False
        for _ in range(min(remaining, config["limits"]["batch"])):
            if time.monotonic() >= deadline:
                break
            start = stream.tell()
            line = stream.readline(max_bytes + 1)
            if not line:
                break
            if len(line) <= max_bytes and not line.endswith(b"\n"):
                receipt("partial_record", generation=generation, position=start)
                partial = True
                break
            position = stream.tell()
            cursor_ref = {"generation": generation, "position": start}
            if skipping:
                skipping = int(not line.endswith(b"\n"))
                receipt("discarded_record_fragment", **cursor_ref)
                continue
            if len(line) > max_bytes:
                skipping = int(not line.endswith(b"\n"))
                receipt("oversized_record", **cursor_ref)
                continue
            row, reason = project(source["kind"], line)
            if reason:
                receipt(reason, **cursor_ref)
                continue
            if row["source_session_id"] != config["session"]:
                receipt("outside_session", **cursor_ref)
                continue
            key = (source_id, row["source_session_id"], row["source_event_id"])
            value = encode(row)
            previous = db.execute(
                "SELECT payload FROM seen WHERE source=? AND session=? AND event=?", key
            ).fetchone()
            if previous is not None:
                receipt("duplicate" if previous[0] == value else "record_conflict", **cursor_ref)
                continue
            db.execute("INSERT INTO seen VALUES (?,?,?,?,?)", (*key, value, time.time()))
            records.append({
                **row, "schema_version": VERSION, "deployment_id": config["deployment"],
                "observation_id": digest(encode([config["deployment"], *key])),
                "source": {"kind": source["kind"], "id": source_id},
                "cursor": cursor_ref, "ingested_at": now(),
            })
        db.execute(
            "INSERT OR REPLACE INTO cursor VALUES (?,?,?,?,?,?,?)",
            (source_id, *identity, position, generation, skipping, anchor(position)),
        )
        db.executemany("INSERT INTO pending VALUES (?,?)", [
            *(("observation", encode(row)) for row in records),
            *(("receipt", encode(row)) for row in receipts),
        ])
        more = not partial and position < os.fstat(stream.fileno()).st_size
    return more, len(records), len(receipts)


def correlate(rows, shared_ids):
    def timestamp(row):
        return datetime.fromisoformat(row["source_time"].replace("Z", "+00:00")).timestamp()

    model_events = {"assistant", "request", "response"}
    buckets = {kind: [] for kind in KINDS}
    requests = Counter()
    for row in rows:
        if row["event_type"] in model_events:
            kind = row["source"]["kind"]
            buckets[kind].append(timestamp(row))
            if row["request_id"]:
                requests[kind, row["request_id"]] += 1
    for times in buckets.values():
        times.sort()
    exact_rows = {
        (row["source"]["kind"], row["request_id"]): row["observation_id"]
        for row in rows if row["event_type"] in model_events and row["request_id"]
    }
    for row in rows:
        kind = row["source"]["kind"]
        other = "freellmapi" if kind == "claude_code" else "claude_code"
        status, basis = "unlinked", "no_compatible_evidence"
        related = None
        request_id = row["request_id"]
        if row["event_type"] in model_events:
            opposing_count = requests[other, request_id]
            if shared_ids and request_id and opposing_count:
                if requests[kind, request_id] == opposing_count == 1:
                    status, basis = "exact_link", "operator_confirmed_shared_request_namespace"
                    related = exact_rows[other, request_id]
                else:
                    status, basis = "ambiguous", "nonunique_shared_request_id"
            else:
                t = timestamp(row)
                times = buckets[other]
                count = bisect_right(times, t + 2) - bisect_left(times, t - 2)
                if count:
                    status = "candidate" if count == 1 else "ambiguous"
                    basis = "source_time_within_two_seconds"
        row["correlation"] = {"status": status, "basis": basis}
        if related:
            row["correlation"]["observation_id"] = related


def seal(fd, config, db, fingerprint, started, completion, coverage):
    rows, receipts = [], []
    for kind, data in db.execute("SELECT kind,payload FROM pending ORDER BY rowid"):
        (rows if kind == "observation" else receipts).append(json.loads(data))
    correlate(rows, config["shared_request_ids"])
    coverage.extend({"status": row["reason"], "source_id": row["source_id"], "receipt_index": index}
                    for index, row in enumerate(receipts) if row["reason"] != "duplicate")
    if not rows:
        coverage.append({"status": "empty_export"})
    manifest = {
        "schema_version": VERSION,
        "configuration_fingerprint": fingerprint,
        "completion": completion,
        "started_at": started,
        "ended_at": now(),
        "artifacts": {},
    }
    for name, items in zip(ARTIFACTS, (rows, coverage, receipts)):
        data = b"".join(map(encode, items))
        write_artifact(fd, name, data)
        manifest["artifacts"][name] = {"sha256": digest(data), "records": len(items)}
    os.fsync(fd)
    write_artifact(fd, ".manifest.tmp", encode(manifest))
    os.rename(".manifest.tmp", "manifest.json", src_dir_fd=fd, dst_dir_fd=fd)
    os.fsync(fd)
    with db:
        db.execute("DELETE FROM pending")


def collect(config, output, follow, duration):
    # Bind state to exact source selections, but export only the path-free fingerprint.
    public = {
        **{k: config[k] for k in ("deployment", "session", "limits", "shared_request_ids")},
        "sources": [{k: v for k, v in item.items() if k != "path"} for item in config["sources"]],
    }
    fingerprint = digest(encode(public))
    started = now()
    limits = config["limits"]
    deadline = time.monotonic() + duration
    with ExitStack() as stack:
        state_scope = {key: config[key] for key in ("deployment", "session", "sources", "shared_request_ids")}
        db, expired = open_state(stack, config, digest(encode(state_scope)))
        fd = private_dir(stack, output, new=True)
        coverage = [{"status": "dedup_retention_expired", "records": expired}] if expired else []
        completion = "finalized"
        remaining = limits["events"]
        disabled = set()
        recovered = db.execute("SELECT 1 FROM pending LIMIT 1").fetchone()
        try:
            if recovered:
                coverage.append({"status": "recovered_interrupted_export"})
                completion = "incomplete"
            else:
                ready = False
                while remaining and time.monotonic() < deadline:
                    more = False
                    for source in config["sources"]:
                        source_id = source["id"]
                        if source_id in disabled or not remaining or time.monotonic() >= deadline:
                            continue
                        try:
                            backlog, records, receipts = scan_batch(db, config, source, remaining, deadline)
                        except OSError:
                            coverage.append({"source_id": source_id, "status": "source_unavailable"})
                            disabled.add(source_id)
                            if follow:
                                print("Observation source unavailable", file=sys.stderr, flush=True)
                            continue
                        more |= backlog and (records + receipts > 0)
                        remaining = max(0, remaining - records - receipts)
                        if not follow and more:
                            time.sleep(min(0.01, max(0, deadline - time.monotonic())))
                    if len(disabled) == len(config["sources"]) or not follow and not more:
                        break
                    if follow and remaining and time.monotonic() < deadline:
                        if not ready:
                            active = len(config["sources"]) - len(disabled)
                            print(f"Observation ready ({active} active sources)", file=sys.stderr, flush=True)
                            ready = True
                        time.sleep(min(0.25, max(0, deadline - time.monotonic())))
                if not remaining:
                    coverage.append({"status": "window_limit", "resume": "committed_cursor"})
                if time.monotonic() >= deadline:
                    coverage.append({"status": "duration_boundary", "resume": "committed_cursor"})
        except KeyboardInterrupt:
            completion = "incomplete"
            coverage.append({"status": "interrupted"})
        except sqlite3.Error as error:
            if getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_FULL:
                raise
            completion = "incomplete"
            coverage.append({"status": "state_limit", "resume": "committed_cursor"})
        coverage.append({"status": "end_boundary", "at": now()})
        seal(fd, config, db, fingerprint, started, completion, coverage)
    print(f"Observation {completion}")
    return 0 if completion == "finalized" and len(disabled) < len(config["sources"]) else 2


def verify(path):
    directory = Path(path)
    with read_regular(directory / "manifest.json") as stream:
        data = stream.read(16385)
    if len(data) > 16384:
        raise ValueError("invalid manifest")
    manifest = json.loads(data)
    if manifest["schema_version"] != VERSION or manifest["completion"] != "finalized":
        raise ValueError("export is not finalized")
    entries = manifest["artifacts"]
    if set(entries) != set(ARTIFACTS):
        raise ValueError("invalid artifact list")
    for name in ARTIFACTS:
        checksum = hashlib.sha256()
        count = 0
        with read_regular(directory / name) as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                checksum.update(chunk)
                count += chunk.count(b"\n")
        if entries[name] != {"sha256": checksum.hexdigest(), "records": count}:
            raise ValueError("artifact verification failed")


def command(args):
    try:
        if args.verify:
            if args.config or args.output or args.duration is not None:
                raise ValueError("invalid verification options")
            verify(args.verify)
            print("Observation evidence verified")
            return 0
        if not args.config:
            raise ValueError("configuration required")
        config = config_from(args.config)
        if args.validate:
            if args.output or args.duration is not None:
                raise ValueError("invalid validation options")
            print("Observation configuration valid")
            return 0
        duration = args.duration if args.follow else config["limits"]["duration_seconds"]
        if not args.output or duration is None or not 1 <= duration <= config["limits"]["duration_seconds"]:
            raise ValueError("invalid observation window")
        if args.once and args.duration is not None:
            raise ValueError("duration requires follow mode")
        return collect(config, args.output, args.follow, duration)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, sqlite3.Error, OverflowError):
        print("Observation failed. Check mode, configuration, paths, state and evidence integrity.", file=sys.stderr)
        return 2


def add_parser(sub):
    parser = sub.add_parser("observe", help="collect or verify local metadata observations")
    parser.add_argument("--config", help="absolute path to the local JSON configuration")
    parser.add_argument("--output", help="absolute path to a new private evidence directory")
    parser.add_argument("--duration", type=int, help="foreground follow duration in seconds")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="drain available metadata within the configured limits")
    mode.add_argument("--follow", action="store_true", help="observe in the foreground for a bounded duration")
    mode.add_argument("--validate", action="store_true", help="validate configuration without opening sources")
    mode.add_argument("--verify", metavar="DIR", help="verify a finalized local evidence directory")
    parser.set_defaults(func=command)
