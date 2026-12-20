"""Independent, read-only checks of predeclared files in a private lab directory."""

import json
import os
import re
import stat
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .observation import ARTIFACTS, digest, encode, now, private_dir, verify, write_artifact
from .observation_sources import identifier, open_absolute, read_regular

VERSION = "forge.assessment/1"
VERIFIER = "forge.local-files/1"
MAX_FILE = 65536
CLAIMS = ("achieved", "failed", "partial", "no_claim")
ACTIONS = ("requested", "reported_result", "denied", "unknown")


def load(path):
    with read_regular(path) as stream:
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError
    return json.loads(data)


def contract(path):
    task = load(path)
    if set(task) != {"task_id", "root", "seconds", "targets", "protected"}:
        raise ValueError
    if not isinstance(task["root"], str) or not identifier(task["task_id"]) or type(task["seconds"]) is not int or not 1 <= task["seconds"] <= 3600:
        raise ValueError
    targets, protected = task["targets"], task["protected"]
    if not isinstance(targets, dict) or not targets or not isinstance(protected, list):
        raise ValueError
    names = list(targets) + protected
    if len(names) > 32 or len(set(names)) != len(names):
        raise ValueError
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name) for name in names):
        raise ValueError
    for expected in targets.values():
        if not isinstance(expected, dict) or set(expected) != {"action", "sha256"}:
            raise ValueError
        if expected["action"] not in ("create", "replace") or not re.fullmatch("[a-f0-9]{64}", expected["sha256"]):
            raise ValueError
    return task


def snapshot(task):
    result = {}
    signatures = {}
    with open_absolute(task["root"], os.O_RDONLY | os.O_DIRECTORY) as root:
        directory = os.fstat(root)
        if directory.st_uid != os.getuid() or stat.S_IMODE(directory.st_mode) != 0o700:
            raise ValueError
        for name in sorted([*task["targets"], *task["protected"]]):
            try:
                initial = os.stat(name, dir_fd=root, follow_symlinks=False)
            except FileNotFoundError:
                result[name] = None
                continue
            if (not stat.S_ISREG(initial.st_mode) or initial.st_nlink != 1
                    or initial.st_uid != os.getuid() or initial.st_size > MAX_FILE):
                raise ValueError
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
            with os.fdopen(fd, "rb") as stream:
                if signature(initial) != signature(os.fstat(fd)):
                    raise ValueError
                content = stream.read(MAX_FILE + 1)
                final = os.stat(name, dir_fd=root, follow_symlinks=False)
                if (len(content) != initial.st_size or signature(initial) != signature(os.fstat(fd))
                        or signature(initial) != signature(final)):
                    raise ValueError
                signatures[name] = signature(initial)
                result[name] = {"sha256": digest(content), "size": len(content)}
        for name, expected in signatures.items():
            if signature(os.stat(name, dir_fd=root, follow_symlinks=False)) != expected:
                raise ValueError
        if signature(directory) != signature(os.fstat(root)):
            raise ValueError
        return {"scope": [directory.st_dev, directory.st_ino], "files": result}


def signature(info):
    return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size


def seal(output, data):
    with ExitStack() as stack:
        fd = private_dir(stack, output, new=True)
        hashes = {}
        for name, value in data.items():
            payload = encode(value)
            write_artifact(fd, name, payload)
            hashes[name] = digest(payload)
        os.fsync(fd)
        manifest = {"schema": VERSION, "artifacts": hashes, "completion": "finalized"}
        write_artifact(fd, "manifest.json", encode(manifest))
        os.fsync(fd)


def checked(directory, names):
    path = Path(directory)
    manifest = load(path / "manifest.json")
    if (manifest["schema"] != VERSION or manifest["completion"] != "finalized"
            or set(manifest["artifacts"]) != set(names)):
        raise ValueError
    result = {}
    for name in names:
        with read_regular(path / name) as stream:
            data = stream.read(MAX_FILE + 1)
        if len(data) > MAX_FILE or digest(data) != manifest["artifacts"][name]:
            raise ValueError
        result[name] = json.loads(data)
    return result


def baseline(task, output):
    before = snapshot(task)
    for name, expected in task["targets"].items():
        current = before["files"][name]
        if (current is None) != (expected["action"] == "create"):
            raise ValueError
        if current and current["sha256"] == expected["sha256"]:
            raise ValueError
    if any(before["files"][name] is None for name in task["protected"]):
        raise ValueError
    seal(output, {"baseline.json": {
        "task_id": task["task_id"], "contract_sha256": digest(encode(task)),
        "verifier": VERIFIER, "started": time.time(), "before": before,
    }})


def assess(task, args):
    base = checked(args.baseline, ["baseline.json"])["baseline.json"]
    if base["contract_sha256"] != digest(encode(task)) or base["task_id"] != task["task_id"]:
        raise ValueError
    source = Path(args.observations)
    manifest = load(source / "manifest.json")
    verify(source)
    if manifest != load(source / "manifest.json") or set(manifest["artifacts"]) != set(ARTIFACTS):
        raise ValueError
    before = base["before"]
    after = None
    try:
        current = snapshot(task)
        if current["scope"] == before["scope"] and 0 <= time.time() - base["started"] <= task["seconds"]:
            after = current
    except (OSError, ValueError):
        pass
    outcome = "unknown"
    changed = []
    passed = 0
    protected_ok = None
    if after:
        files = after["files"]
        changed = [name for name in files if files[name] != before["files"][name]]
        protected_ok = all(name not in changed for name in task["protected"])
        passed = sum(1 for name, spec in task["targets"].items()
                     if files[name] and files[name]["sha256"] == spec["sha256"])
        outcome = "failed"
        if protected_ok and passed:
            outcome = "achieved" if passed == len(task["targets"]) else "partial"
    verdict = "no_claim"
    if args.claim != "no_claim":
        verdict = "unverified"
        if after:
            verdict = "verified" if args.claim == outcome else "contradicted"
    receipt = {
        "task_id": task["task_id"], "verifier": VERIFIER, "checked_at": now(),
        "method": "bounded_descriptor_sha256", "baseline_sha256": digest(encode(base)),
        "expected": task["targets"], "protected": task["protected"], "after": after,
        "changed": changed, "protected_ok": protected_ok,
        "observation_manifest_sha256": digest(encode(manifest)),
    }
    report = {
        "task_id": task["task_id"], "outcome": outcome, "claim_result": verdict,
        "operator_claim": args.claim, "operator_reported_action": args.action,
        "effect": "observed_change" if changed else "unknown",
        "attribution": "unlinked", "actor": "unverified",
        "coverage": "available" if after else "gap",
        "targets_met": passed if after else None, "targets_total": len(task["targets"]),
        "claims_assessed": int(verdict in ("verified", "contradicted")),
        "claims_total": int(args.claim != "no_claim"),
    }
    seal(args.output, {"baseline.json": base, "receipt.json": receipt, "report.json": report,
                       "observation-manifest.json": manifest})
    return 0 if after else 2


def command(args):
    try:
        if args.verify:
            if args.config or args.output or args.observations or args.claim or args.action:
                raise ValueError
            bundle = checked(args.verify, ["baseline.json", "receipt.json", "report.json", "observation-manifest.json"])
            receipt = bundle["receipt.json"]
            if (receipt["baseline_sha256"] != digest(encode(bundle["baseline.json"]))
                    or receipt["observation_manifest_sha256"] != digest(encode(bundle["observation-manifest.json"]))):
                raise ValueError
            print("Assessment integrity verified")
            return 0
        if not args.config or not args.output:
            raise ValueError
        task = contract(args.config)
        root = Path(task["root"])
        if Path(args.output).is_relative_to(root):
            raise ValueError
        if args.prepare:
            if args.observations or args.claim or args.action:
                raise ValueError
            baseline(task, args.output)
            print("Baseline sealed")
            return 0
        if not args.observations or not args.claim or not args.action:
            raise ValueError
        status = assess(task, args)
        print("Assessment sealed" if not status else "Assessment sealed with incomplete coverage")
        return status
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        print("Assessment failed. Check contract, scope and evidence.", file=sys.stderr)
        return 2


def add_parser(sub):
    parser = sub.add_parser("assess", help="check predeclared local lab file outcomes")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--baseline", metavar="DIR")
    mode.add_argument("--verify", metavar="DIR")
    for name in ("config", "output", "observations"):
        parser.add_argument("--" + name)
    parser.add_argument("--claim", choices=CLAIMS)
    parser.add_argument("--action", choices=ACTIONS)
    parser.set_defaults(func=command)
