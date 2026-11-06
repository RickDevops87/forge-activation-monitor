"""Exact model identity: binds every result to a specific checkpoint + tokenizer + dtype.

The identity hash is computed from *content* (artifact hashes, config, tokenizer,
quantization, dtype), not from the filesystem path, so moving a model directory
does not change identity, while changing any weight file does.
"""

from __future__ import annotations

import platform
import re
from pathlib import Path
from typing import Any

from .hashing import sha256_file, sha256_obj

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")
# Config keys that describe location/runtime rather than model content.
_VOLATILE_CONFIG_KEYS = {"_name_or_path", "transformers_version", "_commit_hash", "_attn_implementation_autoset"}


class IdentityMismatchError(RuntimeError):
    """Raised when a profile is used with a model whose identity differs from the profiled one."""


def _hf_revision_from_path(path: Path) -> str | None:
    m = re.search(r"/snapshots/([0-9a-f]{7,64})(/|$)", str(path.resolve()) + "/")
    return m.group(1) if m else None


def hash_artifacts(model_dir: Path, hash_weights: bool = True) -> list[dict[str, Any]]:
    """Hash every regular file in the model directory (non-recursive; symlinks resolved)."""
    records = []
    for p in sorted(model_dir.iterdir()):
        if not p.is_file():
            continue
        real = p.resolve()
        is_weight = p.name.endswith(WEIGHT_SUFFIXES)
        rec: dict[str, Any] = {"name": p.name, "size": real.stat().st_size, "is_weight": is_weight}
        if is_weight and not hash_weights:
            rec["sha256"] = None
            rec["note"] = "weight hashing disabled; size only"
        else:
            rec["sha256"] = sha256_file(real)
        records.append(rec)
    return records


def quantization_info(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    q = getattr(cfg, "quantization_config", None)
    if q is None:
        return {"quantized": False}
    qd = q.to_dict() if hasattr(q, "to_dict") else dict(q)
    return {"quantized": True, "config": qd}


def compute_model_identity(
    model_dir: str | Path,
    model: Any,
    tokenizer: Any,
    dtype: str,
    device: str,
    hash_weights: bool = True,
    model_identifier: str | None = None,
) -> dict[str, Any]:
    import torch
    import transformers

    model_dir = Path(model_dir)
    config = model.config.to_dict()
    clean_config = {k: v for k, v in config.items() if k not in _VOLATILE_CONFIG_KEYS}
    artifacts = hash_artifacts(model_dir, hash_weights=hash_weights)
    tok_info = {
        "class": type(tokenizer).__name__,
        "vocab_size": len(tokenizer),
        "identifier": getattr(tokenizer, "name_or_path", None),
        "revision": _hf_revision_from_path(model_dir),
    }
    quant = quantization_info(model)
    core = {
        "architecture": config.get("architectures") or [type(model).__name__],
        "model_type": config.get("model_type"),
        "config": clean_config,
        "artifacts": [{"name": a["name"], "sha256": a["sha256"], "size": a["size"]} for a in artifacts],
        "tokenizer": {"class": tok_info["class"], "vocab_size": tok_info["vocab_size"]},
        "quantization": quant,
        "dtype": dtype,
    }
    identity_hash = sha256_obj(core)
    return {
        "identity_hash": identity_hash,
        "identity_hash_scope": "architecture, config (minus path/version keys), artifact hashes, tokenizer class/vocab, quantization, dtype",
        "weights_fully_hashed": all(a["sha256"] is not None for a in artifacts),
        "model_identifier": model_identifier or str(model_dir.resolve()),
        "model_path": str(model_dir.resolve()),
        "architecture": core["architecture"],
        "model_type": core["model_type"],
        "num_hidden_layers": getattr(model.config, "num_hidden_layers", None) or getattr(model.config, "n_layer", None),
        "hidden_size": getattr(model.config, "hidden_size", None) or getattr(model.config, "n_embd", None),
        "config": config,
        "model_revision": _hf_revision_from_path(model_dir),
        "tokenizer": tok_info,
        "artifacts": artifacts,
        "quantization": quant,
        "dtype": dtype,
        "environment": {
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "python_version": platform.python_version(),
            "runtime_device": device,
            "platform": platform.platform(),
        },
    }


def verify_identity(expected_hash: str, actual_hash: str, allow_mismatch: bool = False) -> list[str]:
    """Return warnings; raise IdentityMismatchError unless allow_mismatch."""
    if expected_hash == actual_hash:
        return []
    msg = (
        f"MODEL IDENTITY MISMATCH: profile bound to {expected_hash[:16]}..., "
        f"loaded model is {actual_hash[:16]}.... Layer/probe selections do not transfer between models; "
        "re-run `scan` on this model."
    )
    if not allow_mismatch:
        raise IdentityMismatchError(msg)
    return [msg + " (continuing because --allow-identity-mismatch was given; results are NOT valid for the profile)"]
