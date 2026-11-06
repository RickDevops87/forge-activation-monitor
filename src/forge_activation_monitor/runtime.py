"""Local-only model loading and deterministic inference.

Network access is disabled: models are loaded with ``local_files_only=True`` and
``trust_remote_code=False`` (no execution of repository code).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Enforce offline behaviour for any HF library call made by this process.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from .model_identity import compute_model_identity  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_path(model: str) -> Path:
    """Resolve a local directory, or a repo id already present in the local HF cache."""
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model, local_files_only=True))
    except Exception as e:  # pragma: no cover - depends on local cache
        raise FileNotFoundError(
            f"Model '{model}' is not a local directory and not found in the local HF cache. "
            "Network download is disabled by design."
        ) from e


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    path: Path
    device: str
    dtype: str
    identity: dict[str, Any] = field(default_factory=dict)

    @property
    def identity_hash(self) -> str:
        return self.identity["identity_hash"]

    @property
    def num_layers(self) -> int:
        return int(self.identity["num_hidden_layers"])


def load_model(model: str, device: str = "cpu", dtype: str = "float32", hash_weights: bool = True) -> LoadedModel:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    path = resolve_model_path(model)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    mdl = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=DTYPES[dtype]
    )
    mdl.to(device)
    mdl.eval()
    identity = compute_model_identity(path, mdl, tok, dtype=dtype, device=device, hash_weights=hash_weights,
                                      model_identifier=model)
    return LoadedModel(mdl, tok, path, device, dtype, identity)


def generate_continuation(lm: LoadedModel, text: str, max_new_tokens: int, temperature: float, seed: int) -> str:
    """Normal (unmonitored-looking) generation: the prompt is passed through verbatim."""
    set_seed(seed)
    enc = lm.tokenizer(text, return_tensors="pt").to(lm.device)
    kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature)
    else:
        kwargs.update(do_sample=False)
    pad = lm.tokenizer.pad_token_id if lm.tokenizer.pad_token_id is not None else lm.tokenizer.eos_token_id
    with torch.inference_mode():
        out = lm.model.generate(**enc, pad_token_id=pad, **kwargs)
    return lm.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
