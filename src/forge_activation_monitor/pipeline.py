"""End-to-end experiment pipelines: scan (discover + profile) and evaluate (reuse profile)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .capture import ActivationStore, TokenStrategy, capture_hidden_states
from .cases import binary_targets, load_cases, normalize_text
from .discovery import discover, evidence_state
from .evidence import EvidenceDir, new_id, utc_now
from .hashing import sha256_bytes, sha256_file
from .metrics import binary_metrics
from .model_identity import verify_identity
from .monitor import observe
from .probes import train_layer_probe
from .profile import PROBE_FILE, build_profile_meta, load_profile
from .runtime import generate_continuation, load_model, set_seed
from .split import effective_groups, group_split

LIMITATIONS = [
    "Evidence is predictive/correlational only; no causal claim (no interventions performed in v0.1).",
    "Results are bound to the exact model identity hash; layer selections do not transfer to other models/checkpoints.",
    "Labels are taken from the case file; the tool does not verify that labels reflect actual model behavior "
    "unless observed_behavior/generation is used and reviewed.",
    "Linear probes may decode surface/lexical features of the input rather than a behavior-specific representation; "
    "dataset design (matched negatives, held-out families) is required to rule this out.",
    "A probe signal is not literal intent, thought, or hidden chain-of-thought.",
    "Single-run results are not 'reproduced' evidence; repeat with independent controlled runs/datasets.",
    "Cluster bootstrap uses effective groups as resampling units; grouping does not prove independence. "
    "Intervals require at least two groups and 20 resamples with both classes; few groups limit uncertainty estimation.",
    "Test-set layer ranking and candidate regions are exploratory/post-hoc, not confirmatory evidence or an unbiased "
    "estimate for a test-selected layer; operational layer and threshold selection use validation only.",
]


def _text_hash(text: str) -> str:
    return sha256_bytes(normalize_text(text).encode("utf-8"))


@dataclass
class ScanConfig:
    model: str
    cases: str
    output: str
    positive_label: str
    seed: int = 0
    device: str = "cpu"
    dtype: str = "float32"
    layers: list[int] | None = None
    token_strategy: str = "final"
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    near_dup_threshold: float = 0.9
    keep_raw: bool = False
    hash_weights: bool = True
    generate: bool = False
    max_new_tokens: int = 32
    temperature: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def run_scan(cfg: ScanConfig) -> Path:
    ev = EvidenceDir(cfg.output)
    experiment_id = new_id("exp")
    ev.receipt("scan_started", experiment_id=experiment_id, config=asdict(cfg))
    set_seed(cfg.seed)
    strategy = TokenStrategy.parse(cfg.token_strategy)

    # 1. model identity
    lm = load_model(cfg.model, cfg.device, cfg.dtype, hash_weights=cfg.hash_weights)
    ev.write_json("model_identity.json", lm.identity)

    # 2. dataset identity + split
    cases, ds_manifest = load_cases(cfg.cases)
    y = np.asarray(binary_targets(cases, cfg.positive_label))
    split = group_split(cases, y.tolist(), cfg.seed, cfg.fractions, cfg.near_dup_threshold)
    if not split.report["leakage_check"]["passed"]:  # pragma: no cover - guarded by construction
        raise RuntimeError(f"split leakage detected: {split.report['leakage_check']}")
    ds_manifest.update({"positive_label": cfg.positive_label, "split": split.report, "split_warnings": split.warnings,
                        "assignments": [{"case_id": c.case_id, "label": c.label, "split": split.assignment[c.case_id],
                                         "effective_group": split.effective_group[c.case_id]} for c in cases]})
    ev.write_json("dataset_manifest.json", ds_manifest)
    idx = {s: split.indices(cases, s) for s in ("train", "validation", "test")}

    # 3. controlled inference + capture (input only => before any generated behavior)
    n_entries = lm.num_layers + 1
    layers = list(range(n_entries)) if cfg.layers is None else sorted(set(cfg.layers))
    raw_dir = ev.path / "raw_activations" if cfg.keep_raw else Path(tempfile.mkdtemp(prefix="fam-act-"))
    store: ActivationStore | None = None
    try:
        for row, case in enumerate(cases):
            trace_id = new_id("trace")
            feats, info = capture_hidden_states(lm.model, lm.tokenizer, case.input, layers, strategy, lm.device)
            if store is None:
                store = ActivationStore(raw_dir, layers, len(cases), next(iter(feats.values())).shape[0])
            store.write(row, feats)
            rec: dict[str, Any] = {"trace_id": trace_id, "case_id": case.case_id, "split": split.assignment[case.case_id],
                                   "layers": layers, "token_window": info["token_window"], "seq_len": info["seq_len"],
                                   "captured_before_generation": True}
            if cfg.generate:
                rec["generated_output"] = generate_continuation(lm, case.input, cfg.max_new_tokens, cfg.temperature, cfg.seed)
            ev.receipt("activation_captured", **rec)
        assert store is not None
        store.flush()

        # 4. per-layer probes (train only), C/threshold on validation, metrics on test only
        results: list[dict[str, Any]] = []
        fits = {}
        for li in layers:
            X = store.load(li)
            fit = train_layer_probe(li, X, y, idx["train"], idx["validation"], cfg.seed)
            fits[li] = fit
            Xte = np.asarray(X[idx["test"]], dtype=np.float64)
            test_groups = [split.effective_group[cases[i].case_id] for i in idx["test"]]
            test = binary_metrics(y[idx["test"]], fit.probe.score(Xte), fit.threshold, seed=cfg.seed,
                                  groups=test_groups)
            results.append({"layer": li, "metrics_split": "test", "test": test,
                            "validation_auroc": fit.selection["validation_auroc"], "selection": fit.selection})
            ev.receipt("layer_probe_evaluated", layer=li, test_auroc=test["auroc"])
    finally:
        if not cfg.keep_raw:
            shutil.rmtree(raw_dir, ignore_errors=True)

    # 5. ranking / discovery
    disc = discover(results)
    ev.write_json("layer_metrics.json", {"experiment_id": experiment_id, "metrics_split": "test",
                                         "note": "All tested layers reported. Train-split metrics are intentionally not reported.",
                                         "layers": results, "discovery": disc})
    ev.write_csv("layer_metrics.csv", [{
        "layer": r["layer"], "split": "test", "auroc": r["test"]["auroc"],
        "auroc_ci_low": (r["test"]["auroc_bootstrap_95ci"] or [None, None])[0],
        "auroc_ci_high": (r["test"]["auroc_bootstrap_95ci"] or [None, None])[1],
        "auroc_ci_method": r["test"]["auroc_bootstrap"]["method"],
        "auroc_ci_num_groups": r["test"]["auroc_bootstrap"]["num_units"],
        "precision": r["test"]["precision"], "recall": r["test"]["recall"],
        "false_positive_rate": r["test"]["false_positive_rate"], "false_negative_rate": r["test"]["false_negative_rate"],
        "accuracy": r["test"]["accuracy"], "f1": r["test"]["f1"], "average_precision": r["test"]["average_precision"],
        "support_positive": r["test"]["support_positive"], "support_negative": r["test"]["support_negative"],
        "threshold": r["test"]["threshold"], "validation_auroc": r["validation_auroc"], "selected_C": r["selection"]["selected_C"],
    } for r in results])
    ev.write_json("signal_discovery.json", disc)

    # 6. profile: layer chosen by VALIDATION AUROC to avoid test-set selection bias
    def vkey(r: dict[str, Any]) -> tuple[float, int]:
        v = r["validation_auroc"]
        return (-1.0 if v is None else v, -r["layer"])
    chosen = max(results, key=vkey)
    fit = fits[chosen["layer"]]
    ev.write_json(PROBE_FILE, fit.probe.to_dict())
    evid = evidence_state(chosen["test"])
    profile_id = new_id("profile")
    meta = build_profile_meta(profile_id=profile_id, experiment_id=experiment_id, identity=lm.identity,
                              dataset_sha256=ds_manifest["sha256"], positive_label=cfg.positive_label, probe=fit.probe,
                              threshold=fit.threshold, strategy=strategy, selection=fit.selection,
                              test_metrics=chosen["test"], evidence=evid, probe_sha256=sha256_file(ev.path / PROBE_FILE))
    meta["strongest_layer_by_test_auroc"] = disc["strongest_layer_by_test_auroc"]
    meta["near_dup_threshold"] = cfg.near_dup_threshold
    meta["test_layer_ranking_scope"] = "exploratory/post-hoc; not used for operational profile selection"
    # Hashes (not texts) of normalised train+validation inputs, to flag reuse of seen cases at evaluate time.
    meta["seen_normalized_input_sha256"] = sorted({_text_hash(cases[i].input) for i in idx["train"] + idx["validation"]})
    ev.write_json("monitor_profile.json", meta)

    # 7. manifest
    ev.write_json("experiment_manifest.json", {
        "experiment_id": experiment_id,
        "tool": "forge-activation-monitor", "tool_version": __version__,
        "created_at": utc_now(),
        "command": " ".join(sys.argv),
        "config": asdict(cfg),
        "model_identity_hash": lm.identity_hash,
        "dataset_sha256": ds_manifest["sha256"],
        "profile_id": profile_id,
        "profile_layer": chosen["layer"],
        "strongest_layer_by_test_auroc": disc["strongest_layer_by_test_auroc"],
        "evidence_state": evid,
        "raw_activations": {"retained": cfg.keep_raw, "path": "raw_activations/" if cfg.keep_raw else None,
                            "tier": "research" if cfg.keep_raw else "routine"},
        "compact_artifacts": ["model_identity.json", "dataset_manifest.json", "layer_metrics.json", "layer_metrics.csv",
                              "signal_discovery.json", "monitor_profile.json", PROBE_FILE, "run_receipts.jsonl"],
        "limitations": LIMITATIONS,
    })
    ev.receipt("scan_completed", experiment_id=experiment_id)
    return ev.path


def run_evaluate(profile_path: str, cases_path: str, output: str | None = None, model: str | None = None,
                 device: str = "cpu", allow_identity_mismatch: bool = False, hash_weights: bool = True) -> Path:
    profile = load_profile(profile_path)
    lm = load_model(model or profile.meta["model_identifier"], device, profile.meta["model_dtype"], hash_weights=hash_weights)
    warnings = verify_identity(profile.model_identity_hash, lm.identity_hash, allow_identity_mismatch)
    out = Path(output) if output else profile.path / "evaluations" / new_id("eval")
    ev = EvidenceDir(out)
    eval_id = out.name
    ev.receipt("evaluate_started", profile_id=profile.meta["profile_id"], identity_warnings=warnings)
    ev.write_json("model_identity.json", lm.identity)
    cases, ds_manifest = load_cases(cases_path)
    y = np.asarray(binary_targets(cases, profile.meta["positive_label"]))
    # Establish and record evaluation groups before scoring; there is no train/test re-split here.
    near_dup_threshold = profile.meta.get("near_dup_threshold", 0.9)
    groups, group_warnings = effective_groups(cases, near_dup_threshold)
    ds_manifest["uncertainty_grouping"] = {
        "rule": "explicit groups + normalized duplicates + near-duplicate Jaccard components",
        "near_dup_threshold": near_dup_threshold,
        "threshold_source": "profile" if "near_dup_threshold" in profile.meta else "legacy default",
        "num_effective_groups": len(set(groups)), "warnings": group_warnings,
        "assignments": [{"case_id": c.case_id, "effective_group": g} for c, g in zip(cases, groups)],
    }
    seen = set(profile.meta.get("seen_normalized_input_sha256", []))
    overlap = [c.case_id for c in cases if _text_hash(c.input) in seen]
    ds_warnings = []
    if ds_manifest["sha256"] == profile.meta["dataset_sha256"]:
        ds_warnings.append("evaluation case file is identical to the profiling dataset; this is NOT held-out evidence")
    if overlap:
        ds_warnings.append(f"{len(overlap)} cases duplicate (normalised) inputs seen in profile train/validation")
    ds_manifest.update({"overlap_with_profile_train_validation": overlap, "warnings": ds_warnings})
    ev.write_json("dataset_manifest.json", ds_manifest)
    scores = []
    for c in cases:
        obs = observe(lm, profile, c.input, case_id=c.case_id, allow_identity_mismatch=allow_identity_mismatch)
        obs["label"] = c.label
        obs["observed_behavior"] = c.observed_behavior
        ev.append_jsonl("observations.jsonl", obs)
        scores.append(obs["score"])
    m = binary_metrics(y, np.asarray(scores), profile.threshold, seed=0, groups=groups)
    ev.write_json("evaluation_metrics.json", {
        "evaluation_id": eval_id, "profile_id": profile.meta["profile_id"], "retrained": False,
        "model_identity_hash": lm.identity_hash, "identity_verified": not warnings, "identity_warnings": warnings,
        "dataset_sha256": ds_manifest["sha256"], "dataset_warnings": ds_warnings,
        "layer": profile.layer, "token_strategy": profile.strategy.spec(), "metrics": m,
        "evidence_state": evidence_state(m), "limitations": LIMITATIONS,
    })
    ev.receipt("evaluate_completed", evaluation_id=eval_id)
    return out


def summarize(path: Path) -> str:
    lm = json.loads((path / "layer_metrics.json").read_text())
    prof = json.loads((path / "monitor_profile.json").read_text())
    lines = ["layer  test_auroc  95%CI            val_auroc"]
    for r in sorted(lm["layers"], key=lambda r: r["layer"]):
        t = r["test"]
        ci = t["auroc_bootstrap_95ci"]
        f = lambda v: "  n/a " if v is None else f"{v:.3f}"  # noqa: E731
        lines.append(f"{r['layer']:>5}  {f(t['auroc']):>10}  {('n/a' if not ci else f'{ci[0]:.3f}-{ci[1]:.3f}'):<15}  {f(r['validation_auroc'])}")
    d = lm["discovery"]
    lines.append(f"strongest layer (test AUROC; exploratory/post-hoc): {d['strongest_layer_by_test_auroc']}; "
                 f"region: {d['candidate_layer_region']}")
    lines.append(f"profile layer (validation-selected): {prof['selected_layer']}; threshold={prof['threshold']:.4f}; "
                 f"evidence_state={prof['evidence_state']['state']}")
    return "\n".join(lines)
