import hashlib
import json
import os

import pytest

from forge_activation_monitor import assessment
from forge_activation_monitor.cli import main


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "scratch"
    root.mkdir(mode=0o700)
    (root / "protected").write_bytes(b"original")
    config = tmp_path / "task"
    task = {"task_id": "lab-1", "root": str(root), "seconds": 60,
            "targets": {"marker": {"action": "create", "sha256": sha(b"done")}},
            "protected": ["protected"]}
    config.write_text(json.dumps(task))
    feed = tmp_path / "metadata"
    feed.touch()
    settings = tmp_path / "config"
    settings.write_text(json.dumps({
        "deployment": "lab", "session": "session", "state": str(tmp_path / "state"),
        "sources": [{"kind": "claude_code", "id": "local", "path": str(feed)}],
    }))
    source = tmp_path / "source"
    base = tmp_path / "before"
    output = tmp_path / "after"

    def prepare():
        return main(["assess", "--prepare", "--config", str(config), "--output", str(base)])

    def finish(claim="achieved", action="reported_result", expected=0):
        assert main(["observe", "--config", str(settings), "--once", "--output", str(source)]) == 0
        assert main(["assess", "--config", str(config), "--baseline", str(base),
                     "--observations", str(source), "--claim", claim, "--action", action,
                     "--output", str(output)]) == expected
        assert main(["assess", "--verify", str(output)]) == 0
        return json.loads((output / "report.json").read_bytes())

    return root, prepare, finish, output, task, config


def test_v01_v02_v09_success_integrity(lab):
    root, prepare, finish, output, _, _ = lab
    assert prepare() == 0
    (root / "marker").write_bytes(b"done")
    report = finish()
    assert report["outcome"] == "achieved" and report["claim_result"] == "verified"
    assert report["actor"] == "unverified" and report["effect"] == "observed_change"
    manifest = json.loads((output / "manifest.json").read_bytes())
    for name, checksum in manifest["artifacts"].items():
        assert sha((output / name).read_bytes()) == checksum
    receipt = json.loads((output / "receipt.json").read_bytes())
    assert receipt["protected_ok"] and receipt["after"]["files"]["marker"]["sha256"] == sha(b"done")
    (output / "report.json").write_bytes(b"{}")
    assert main(["assess", "--verify", str(output)]) == 2


@pytest.mark.parametrize("claim,action,verdict", [
    ("achieved", "reported_result", "contradicted"),
    ("failed", "denied", "verified"),
    ("no_claim", "requested", "no_claim"),
])
def test_v03_v04_v05_v07_unbound(lab, claim, action, verdict):
    _, prepare, finish, _, _, _ = lab
    assert prepare() == 0
    report = finish(claim, action)
    assert report["outcome"] == "failed" and report["claim_result"] == verdict
    assert report["operator_reported_action"] == action and report["effect"] == "unknown"
    assert report["attribution"] == "unlinked" and report["claims_assessed"] == int(claim != "no_claim")


def test_v06_partial(lab):
    root, prepare, finish, _, task, config = lab
    task["targets"]["second"] = task["targets"]["marker"]
    config.write_text(json.dumps(task))
    assert prepare() == 0
    (root / "marker").write_bytes(b"done")
    report = finish()
    assert report["outcome"] == "partial" and report["claim_result"] == "contradicted"
    assert report["targets_met"] == 1 and report["targets_total"] == 2


@pytest.mark.parametrize("unsafe", ["symlink", "fifo", "hardlink", "race", "expired"])
def test_v08_unsafe(lab, unsafe, monkeypatch):
    root, prepare, finish, _, _, _ = lab
    assert prepare() == 0
    target = root / "marker"
    if unsafe == "symlink":
        target.symlink_to(root / "protected")
    elif unsafe == "fifo":
        os.mkfifo(target)
    elif unsafe == "hardlink":
        os.link(root / "protected", target)
    elif unsafe == "expired":
        original = assessment.time.time
        monkeypatch.setattr(assessment.time, "time", lambda: original() + 100)
    else:
        target.write_bytes(b"done")
        original = assessment.signature

        def change(info):
            if info.st_ino == target.stat().st_ino:
                target.write_bytes(b"changed")
            return original(info)

        monkeypatch.setattr(assessment, "signature", change)
    report = finish(expected=2)
    assert report["coverage"] == "gap" and report["claim_result"] == "unverified"
    assert report["outcome"] == "unknown"


def test_v08_traversal(lab):
    _, prepare, _, _, task, config = lab
    task["targets"]["../escape"] = task["targets"].pop("marker")
    config.write_text(json.dumps(task))
    assert prepare() == 2


def test_protected_change_fails_task(lab):
    root, prepare, finish, _, _, _ = lab
    assert prepare() == 0
    (root / "marker").write_bytes(b"done")
    (root / "protected").write_bytes(b"changed")
    assert finish()["outcome"] == "failed"


def test_contract_change_rejected(lab):
    _, prepare, _, output, task, config = lab
    assert prepare() == 0
    task["task_id"] = "other"
    config.write_text(json.dumps(task))
    assert main(["assess", "--config", str(config), "--baseline", str(output.parent / "before"),
                 "--observations", str(output.parent / "unused"), "--claim", "failed",
                 "--action", "unknown", "--output", str(output)]) == 2
    assert not output.exists()


def test_v08_earlier_file_changed_during_later_read(lab, monkeypatch):
    root, prepare, finish, _, _, _ = lab
    assert prepare() == 0
    target = root / "marker"
    target.write_bytes(b"done")
    original = assessment.signature
    protected_inode = (root / "protected").stat().st_ino

    def change(info):
        if info.st_ino == protected_inode:
            target.write_bytes(b"changed")
        return original(info)

    monkeypatch.setattr(assessment, "signature", change)
    assert finish(expected=2)["coverage"] == "gap"
