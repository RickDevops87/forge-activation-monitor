"""Passive hidden-state capture.

Capture uses ``output_hidden_states=True`` on a forward pass over the *unmodified*
input only. No hooks are registered, no tensors are modified, and nothing is
added to the prompt. Because only the input is processed, the captured
representation precedes any generated (behavioral) token.

Layer index convention (HF ``hidden_states`` tuple): 0 = embedding output,
i = output of transformer block i (1..num_layers). For many HF architectures
the final entry already has the final layer norm applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class TokenStrategy:
    kind: str  # "final" | "position" | "mean"
    position: int | None = None
    start: int | None = None
    end: int | None = None

    @classmethod
    def parse(cls, spec: str) -> "TokenStrategy":
        """'final' | 'position:<i>' | 'mean:<start>:<end>' (python slice semantics, end optional)."""
        if spec in ("final", "final_input_token"):
            return cls("final")
        parts = spec.split(":")
        if parts[0] == "position" and len(parts) == 2:
            return cls("position", position=int(parts[1]))
        if parts[0] == "mean" and len(parts) in (2, 3):
            start = int(parts[1]) if parts[1] else 0
            end = int(parts[2]) if len(parts) == 3 and parts[2] else None
            return cls("mean", start=start, end=end)
        raise ValueError(f"invalid token strategy '{spec}'")

    def spec(self) -> str:
        if self.kind == "final":
            return "final"
        if self.kind == "position":
            return f"position:{self.position}"
        return f"mean:{self.start}:{'' if self.end is None else self.end}"

    def resolve(self, seq_len: int) -> tuple[int, int]:
        """Return the concrete [start, end) token window."""
        if self.kind == "final":
            return seq_len - 1, seq_len
        if self.kind == "position":
            p = self.position if self.position >= 0 else seq_len + self.position
            if not 0 <= p < seq_len:
                raise ValueError(f"token position {self.position} out of range for length {seq_len}")
            return p, p + 1
        s, e, _ = slice(self.start, self.end).indices(seq_len)
        if e <= s:
            raise ValueError(f"empty mean window {self.spec()} for length {seq_len}")
        return s, e


def capture_hidden_states(
    model: Any, tokenizer: Any, text: str, layers: list[int] | None, strategy: TokenStrategy, device: str = "cpu"
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    enc = tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(**enc, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    seq_len = int(enc["input_ids"].shape[1])
    s, e = strategy.resolve(seq_len)
    layer_ids = list(range(len(hs))) if layers is None else layers
    result: dict[int, np.ndarray] = {}
    for li in layer_ids:
        if not 0 <= li < len(hs):
            raise ValueError(f"layer {li} out of range (0..{len(hs) - 1})")
        result[li] = hs[li][0, s:e].float().mean(dim=0).cpu().numpy().astype(np.float32)
    info = {"seq_len": seq_len, "token_window": [s, e], "num_hidden_state_entries": len(hs)}
    return result, info


class ActivationStore:
    """Incremental on-disk per-layer feature matrices (memmap), avoiding all-in-RAM storage."""

    def __init__(self, directory: Path, layers: list[int], n_cases: int, dim: int):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.layers = layers
        self.arrays = {
            li: np.lib.format.open_memmap(self.directory / f"layer_{li:03d}.npy", mode="w+",
                                          dtype=np.float32, shape=(n_cases, dim))
            for li in layers
        }

    def write(self, row: int, feats: dict[int, np.ndarray]) -> None:
        for li, v in feats.items():
            self.arrays[li][row] = v

    def flush(self) -> None:
        for a in self.arrays.values():
            a.flush()

    def load(self, layer: int) -> np.ndarray:
        return np.load(self.directory / f"layer_{layer:03d}.npy", mmap_mode="r")
