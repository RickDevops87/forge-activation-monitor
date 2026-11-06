"""Layer ranking and candidate-region identification (no semantic interpretation)."""

from __future__ import annotations

from typing import Any


def _key(m: dict[str, Any]) -> float:
    v = m.get("auroc")
    return -1.0 if v is None else v


def discover(layer_results: list[dict[str, Any]], region_tolerance: float = 0.05,
             min_support_per_class: int = 10) -> dict[str, Any]:
    """layer_results: [{"layer": int, "test": metrics, "validation_auroc": float|None}, ...]"""
    ranked = sorted(layer_results, key=lambda r: (-_key(r["test"]), r["layer"]))
    ranked_layers = [{"rank": i + 1, "layer": r["layer"], "test_auroc": r["test"]["auroc"],
                      "test_auroc_95ci": r["test"]["auroc_bootstrap_95ci"],
                      "test_auroc_bootstrap": r["test"].get("auroc_bootstrap"),
                      "validation_auroc": r.get("validation_auroc")} for i, r in enumerate(ranked)]
    notes: list[str] = [
        "Test-set layer ranking and candidate regions are exploratory/post-hoc, not confirmatory evidence or an "
        "unbiased estimate for a test-selected layer. The operational profile is selected on validation only.",
        "Metrics are predictive/correlational evidence under this experiment only; no causal claim is made.",
        "Layer indices are specific to this exact model identity and must not be transferred to other models.",
        "A well-performing layer region is not given a semantic explanation by this tool.",
    ]
    best = ranked[0] if ranked else None
    region: dict[str, Any] | None = None
    if best and best["test"]["auroc"] is not None:
        cutoff = best["test"]["auroc"] - region_tolerance
        strong = {r["layer"] for r in layer_results if r["test"]["auroc"] is not None and r["test"]["auroc"] >= cutoff}
        lo = hi = best["layer"]
        while lo - 1 in strong:
            lo -= 1
        while hi + 1 in strong:
            hi += 1
        region = {"start_layer": lo, "end_layer": hi, "rule": f"contiguous layers with test AUROC >= best - {region_tolerance}",
                  "other_strong_layers_outside_region": sorted(strong - set(range(lo, hi + 1)))}
        ci = best["test"]["auroc_bootstrap_95ci"]
        if ci and ci[1] - ci[0] > 0.2:
            notes.append(f"Wide AUROC CI on strongest layer ({ci[0]:.3f}-{ci[1]:.3f}): ranking between layers is uncertain.")
        sp, sn = best["test"]["support_positive"], best["test"]["support_negative"]
        if min(sp, sn) < min_support_per_class:
            notes.append(f"Small held-out test support (pos={sp}, neg={sn}); results are low-confidence.")
        if 0 in strong:
            notes.append("The embedding layer (0) is within tolerance of the best layer: the label is largely "
                         "decodable from input token identity, so the signal may be lexical rather than a "
                         "deeper pre-behavior representation.")
        if all(r["test"]["auroc"] is not None and r["test"]["auroc"] > 0.99 for r in layer_results):
            notes.append("Near-perfect AUROC at every layer (incl. embeddings) suggests the label may be "
                         "decodable from surface tokens; this is not evidence of a deeper internal signal.")
    else:
        notes.append("AUROC unavailable on test set; no strongest layer can be determined.")
    return {
        "analysis_scope": "exploratory/post-hoc test-set comparison",
        "strongest_layer_by_test_auroc": best["layer"] if best else None,
        "ranked_layers": ranked_layers,
        "candidate_layer_region": region,
        "uncertainty_notes": notes,
    }


def evidence_state(test_metrics: dict[str, Any], min_support_per_class: int = 10) -> dict[str, Any]:
    """Conservative evidence state for the profiled layer. Never returns 'causal_signal'."""
    ci = test_metrics.get("auroc_bootstrap_95ci")
    support = min(test_metrics["support_positive"], test_metrics["support_negative"])
    clustered = test_metrics.get("auroc_bootstrap", {}).get("method") == "cluster"
    if clustered and ci and ci[0] > 0.5 and support >= min_support_per_class:
        state = "predictive_signal"
        why = f"held-out test AUROC 95% cluster-bootstrap CI lower bound {ci[0]:.3f} > 0.5 with >= {min_support_per_class} cases/class"
    else:
        state = "observed"
        why = "activations measured, but held-out evidence does not meet the predictive_signal bar"
    return {"state": state, "reason": why,
            "reproduced_predictive_signal": "not established by a single run; requires independent repeated runs",
            "causal_signal": "NOT AVAILABLE in v0.1 (requires intervention experiments)"}
