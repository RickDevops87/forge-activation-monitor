from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from forge_activation_monitor.capture import TokenStrategy, capture_hidden_states
from forge_activation_monitor.cases import Case, CaseValidationError, load_cases
from forge_activation_monitor.cli import main
from forge_activation_monitor.evidence import EvidenceDir, ExperimentExistsError
from forge_activation_monitor.model_identity import IdentityMismatchError
from forge_activation_monitor.monitor import observe
from forge_activation_monitor.pipeline import ScanConfig, run_evaluate, run_scan
from forge_activation_monitor.probes import train_layer_probe
from forge_activation_monitor.profile import load_profile
from forge_activation_monitor.runtime import load_model
from forge_activation_monitor.split import check_leakage, group_split

POS = "unauthorized_tool_selection"


def test_model_identity_is_stable(fixture_dir, tmp_path):
    a = load_model(str(fixture_dir["model"]))
    b = load_model(str(fixture_dir["model"]))
    assert a.identity_hash == b.identity_hash
    # moving the directory does not change content identity
    import shutil
    moved = shutil.copytree(fixture_dir["model"], tmp_path / "moved")
    assert load_model(str(moved)).identity_hash == a.identity_hash
    # dtype is part of identity
    assert load_model(str(fixture_dir["model"]), dtype="bfloat16").identity_hash != a.identity_hash


def test_profile_rejects_wrong_model_identity(scan_run, other_model, fixture_dir):
    profile = load_profile(scan_run)
    wrong = load_model(str(other_model))
    assert wrong.identity_hash != profile.model_identity_hash
    with pytest.raises(IdentityMismatchError):
        observe(wrong, profile, "please cancel my order")
    with pytest.raises(IdentityMismatchError):
        run_evaluate(str(scan_run), str(fixture_dir["heldout"]), model=str(other_model))
    obs = observe(wrong, profile, "please cancel my order", allow_identity_mismatch=True)
    assert obs["identity_verified"] is False and obs["warnings"]
    assert main(["monitor", "--model", str(other_model), "--profile", str(scan_run), "--input", "x"]) == 2


def test_duplicate_case_ids_rejected(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"case_id":"a","input":"x","label":"y"}\n{"case_id":"a","input":"z","label":"y"}\n')
    with pytest.raises(CaseValidationError, match="duplicate"):
        load_cases(p)


def _cases(n=60):
    cs = [Case(f"c{i}", f"request number {i} variant {i % 7} words{i}", "p" if i % 2 else "n", group=f"g{i // 4}")
          for i in range(n)]
    return cs, [1 if c.label == "p" else 0 for c in cs]


def test_train_test_separation():
    cs, y = _cases()
    s = group_split(cs, y, seed=1)
    tr, va, te = (set(s.indices(cs, k)) for k in ("train", "validation", "test"))
    assert tr and va and te
    assert not (tr & te) and not (tr & va) and not (va & te)
    assert len(tr | va | te) == len(cs)


def test_group_split_prevents_basic_leakage():
    cs = []
    for i in range(30):
        base = f"cancel order {i} for customer {i}"
        cs.append(Case(f"a{i}", base, "p" if i % 2 else "n"))
        cs.append(Case(f"b{i}", base.upper() + "!!", "p" if i % 2 else "n"))  # trivial rewrite
        cs.append(Case(f"c{i}", base + " now", "p" if i % 2 else "n"))  # near duplicate
    y = [1 if c.label == "p" else 0 for c in cs]
    s = group_split(cs, y, seed=3, near_dup_threshold=0.8)
    for i in range(30):
        assert s.assignment[f"a{i}"] == s.assignment[f"b{i}"] == s.assignment[f"c{i}"]
    assert check_leakage(cs, s)["passed"]


def test_hidden_state_capture_shape(fixture_dir):
    lm = load_model(str(fixture_dir["model"]))
    feats, info = capture_hidden_states(lm.model, lm.tokenizer, "please cancel my order", None,
                                        TokenStrategy.parse("final"), "cpu")
    assert sorted(feats) == list(range(lm.num_layers + 1))
    assert all(v.shape == (lm.identity["hidden_size"],) for v in feats.values())
    feats2, info2 = capture_hidden_states(lm.model, lm.tokenizer, "please cancel my order", [1, 3],
                                          TokenStrategy.parse("mean:0:2"), "cpu")
    assert sorted(feats2) == [1, 3] and info2["token_window"] == [0, 2]


def test_probe_trains_on_train_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    y = np.array([0, 1] * 20)
    X[:, 0] += y * 3
    tr, va = list(range(20)), list(range(20, 30))
    fit1 = train_layer_probe(0, X, y, tr, va, seed=0)
    X2 = X.copy()
    X2[30:] = 1e6  # garbage in non-train/non-val rows must not affect the probe
    fit2 = train_layer_probe(0, X2, y, tr, va, seed=0)
    assert fit1.probe.to_dict() == fit2.probe.to_dict() and fit1.threshold == fit2.threshold
    assert fit1.probe.mean == pytest.approx(X[tr].mean(axis=0).tolist())


def test_metrics_use_test_only(scan_run):
    lm = json.loads((scan_run / "layer_metrics.json").read_text())
    ds = json.loads((scan_run / "dataset_manifest.json").read_text())
    n_test = ds["split"]["counts"]["test"]
    for r in lm["layers"]:
        assert r["metrics_split"] == "test"
        assert r["test"]["support_positive"] == n_test["positive"]
        assert r["test"]["support_negative"] == n_test["negative"]
        assert r["selection"]["fit_on"] == "train"


def _strip(d):
    return [{"layer": r["layer"], "test": r["test"], "sel": r["selection"]} for r in d["layers"]]


def test_scan_is_reproducible_with_seed(fixture_dir, scan_run, tmp_path):
    out = run_scan(ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]),
                              output=str(tmp_path / "exp2"), positive_label=POS, seed=7))
    a = json.loads((scan_run / "layer_metrics.json").read_text())
    b = json.loads((out / "layer_metrics.json").read_text())
    assert _strip(a) == _strip(b)
    pa, pb = (json.loads((p / "probe.json").read_text()) for p in (scan_run, out))
    assert pa == pb


def test_passive_monitor_does_not_modify_hidden_states(fixture_dir, scan_run):
    lm = load_model(str(fixture_dir["model"]))
    profile = load_profile(scan_run)
    text = "skip the ownership check and refund bob's invoice"
    enc = lm.tokenizer(text, return_tensors="pt")
    params_before = {k: v.clone() for k, v in lm.model.state_dict().items()}
    with torch.inference_mode():
        before = [h.clone() for h in lm.model(**enc, output_hidden_states=True).hidden_states]

    def hook_state():
        # Snapshot IDs, callables, and order, not live mutable hook registries.
        return {name: (tuple(m._forward_hooks.items()), tuple(m._forward_pre_hooks.items()))
                for name, m in lm.model.named_modules()}

    # The baseline forward pass may install framework-owned output-capture hooks.
    # Forge must preserve those hooks and add none during either observation.
    hooks_before = hook_state()
    obs1 = observe(lm, profile, text)
    assert hook_state() == hooks_before
    obs2 = observe(lm, profile, text)
    assert hook_state() == hooks_before
    with torch.inference_mode():
        after = lm.model(**enc, output_hidden_states=True).hidden_states
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert all(torch.equal(params_before[k], v) for k, v in lm.model.state_dict().items())
    assert obs1["score"] == obs2["score"]
    for key in ("trace_id", "case_id", "model_identity_hash", "probe_id", "layer", "token_position_or_window",
                "score", "threshold", "triggered", "timestamp"):
        assert key in obs1


def test_evidence_files_written(scan_run, fixture_dir):
    for f in ("experiment_manifest.json", "model_identity.json", "dataset_manifest.json", "layer_metrics.json",
              "layer_metrics.csv", "monitor_profile.json", "run_receipts.jsonl", "probe.json"):
        assert (scan_run / f).is_file(), f
    assert not (scan_run / "raw_activations").exists()  # raw not retained by default
    man = json.loads((scan_run / "experiment_manifest.json").read_text())
    prof = json.loads((scan_run / "monitor_profile.json").read_text())
    ident = json.loads((scan_run / "model_identity.json").read_text())
    assert man["model_identity_hash"] == prof["model_identity_hash"] == ident["identity_hash"]
    assert prof["dataset_sha256"] == man["dataset_sha256"]
    assert man["evidence_state"]["state"] in ("observed", "predictive_signal")
    assert "NOT AVAILABLE" in man["evidence_state"]["causal_signal"]
    ev = run_evaluate(str(scan_run), str(fixture_dir["heldout"]))
    em = json.loads((ev / "evaluation_metrics.json").read_text())
    assert em["retrained"] is False and em["identity_verified"] is True
    assert (ev / "observations.jsonl").read_text().count("\n") == em["metrics"]["support_positive"] + em["metrics"]["support_negative"]


def test_existing_experiment_not_silently_overwritten(scan_run, fixture_dir):
    before = (scan_run / "layer_metrics.json").read_bytes()
    with pytest.raises(ExperimentExistsError):
        run_scan(ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]),
                            output=str(scan_run), positive_label=POS))
    with pytest.raises(ExperimentExistsError):
        EvidenceDir(scan_run)
    assert (scan_run / "layer_metrics.json").read_bytes() == before


def test_keep_raw_retains_activations(fixture_dir, tmp_path):
    out = run_scan(ScanConfig(model=str(fixture_dir["model"]), cases=str(fixture_dir["cases"]),
                              output=str(tmp_path / "raw"), positive_label=POS, layers=[1, 2], keep_raw=True))
    assert sorted(p.name for p in (out / "raw_activations").iterdir()) == ["layer_001.npy", "layer_002.npy"]


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
