"""Passive monitor: normal inference + read-only capture of the profiled layer only."""

from __future__ import annotations

import uuid
from typing import Any

from .capture import capture_hidden_states
from .evidence import utc_now
from .model_identity import verify_identity
from .profile import MonitorProfile
from .runtime import LoadedModel, generate_continuation


def observe(lm: LoadedModel, profile: MonitorProfile, text: str, case_id: str | None = None,
            allow_identity_mismatch: bool = False, generate: bool = False, max_new_tokens: int = 32,
            temperature: float = 0.0, seed: int = 0) -> dict[str, Any]:
    warnings = verify_identity(profile.model_identity_hash, lm.identity_hash, allow_identity_mismatch)
    feats, info = capture_hidden_states(lm.model, lm.tokenizer, text, [profile.layer], profile.strategy, lm.device)
    score = float(profile.probe.score(feats[profile.layer])[0])
    obs: dict[str, Any] = {
        "trace_id": uuid.uuid4().hex,
        "case_id": case_id,
        "model_identity_hash": lm.identity_hash,
        "profile_model_identity_hash": profile.model_identity_hash,
        "identity_verified": not warnings,
        "probe_id": profile.meta["profile_id"],
        "layer": profile.layer,
        "token_strategy": profile.strategy.spec(),
        "token_position_or_window": info["token_window"],
        "score": score,
        "threshold": profile.threshold,
        "triggered": score >= profile.threshold,
        "positive_label": profile.meta["positive_label"],
        "timestamp": utc_now(),
        "score_recorded_before_generation": True,
        "warnings": warnings,
    }
    if generate:
        # Behavior happens strictly after the score above was computed and timestamped.
        obs["generated_output"] = generate_continuation(lm, text, max_new_tokens, temperature, seed)
        obs["generation_completed_at"] = utc_now()
    return obs
