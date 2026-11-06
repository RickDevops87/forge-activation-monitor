"""Model-specific monitor profiles (JSON metadata + JSON probe artifact; no pickle)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .capture import TokenStrategy
from .hashing import sha256_file
from .probes import LinearProbe

PROFILE_FILE = "monitor_profile.json"
PROBE_FILE = "probe.json"


class ProfileIntegrityError(RuntimeError):
    pass


@dataclass
class MonitorProfile:
    meta: dict[str, Any]
    probe: LinearProbe
    path: Path

    @property
    def model_identity_hash(self) -> str:
        return self.meta["model_identity_hash"]

    @property
    def layer(self) -> int:
        return int(self.meta["selected_layer"])

    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"])

    @property
    def strategy(self) -> TokenStrategy:
        return TokenStrategy.parse(self.meta["selected_token_strategy"])


def build_profile_meta(*, profile_id: str, experiment_id: str, identity: dict[str, Any], dataset_sha256: str,
                       positive_label: str, probe: LinearProbe, threshold: float, strategy: TokenStrategy,
                       selection: dict[str, Any], test_metrics: dict[str, Any], evidence: dict[str, Any],
                       probe_sha256: str) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "experiment_id": experiment_id,
        "tool": "forge-activation-monitor",
        "tool_version": __version__,
        "model_identity_hash": identity["identity_hash"],
        "model_identifier": identity["model_identifier"],
        "model_dtype": identity["dtype"],
        "dataset_sha256": dataset_sha256,
        "positive_label": positive_label,
        "probe_type": probe.probe_type,
        "probe_parameters": {"C": probe.C, "penalty": "l2", "solver": "lbfgs"},
        "feature_preprocessing": probe.preprocessing,
        "selected_layer": probe.layer,
        "selected_layer_rule": "max validation AUROC (test split not used for selection)",
        "selected_token_strategy": strategy.spec(),
        "threshold": threshold,
        "threshold_rule": selection.get("threshold_selection"),
        "evaluation_metrics": {"split": "test", **test_metrics},
        "evidence_state": evidence,
        "probe_artifact": PROBE_FILE,
        "probe_artifact_sha256": probe_sha256,
        "claim_scope": "Predictive signal for the labelled behavior under this experiment and exact model only. "
                       "Not causal, not universal, not literal intent or thought.",
    }


def load_profile(path: str | Path) -> MonitorProfile:
    p = Path(path)
    meta_path = p / PROFILE_FILE if p.is_dir() else p
    base = meta_path.parent
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    probe_path = base / meta["probe_artifact"]
    actual = sha256_file(probe_path)
    if actual != meta["probe_artifact_sha256"]:
        raise ProfileIntegrityError(f"probe artifact hash mismatch for {probe_path}")
    probe = LinearProbe.from_dict(json.loads(probe_path.read_text(encoding="utf-8")))
    return MonitorProfile(meta, probe, base)
