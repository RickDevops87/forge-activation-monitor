"""Explicitly invoked local predictive sensor; no imports of ML until scoring.

The hosted monitor never imports this adapter. There are no identity bypasses,
provider clients, generation calls, activation stores, or authorization decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from . import __version__
from .events import (
    CaptureLimitation, Content, EventType, InputProjection, ModelResponse,
    SecurityEvent, SidecarDetails, SidecarFailure, SidecarSignal, ToolRequest,
    SIDECAR_LIMITATIONS, _sha256,
)
from .evidence import new_id, utc_now
from .hashing import canonical_json, sha256_bytes, sha256_file
from .provenance import Provenance

if TYPE_CHECKING:
    from .event_monitor import HostedEventMonitor


def project_input(source: SecurityEvent, projection: InputProjection,
                  context: Iterable[SecurityEvent] = ()) -> str:
    """Exact text or canonical JSON fields in caller-selected order; no framing.

    Hash-only content cannot be scored. No source text is copied into output
    evidence. The full projection and hashes permit reconstruction from events.
    """
    events = {source.event_id: source}
    for event in context:
        if event.event_id in events:
            raise ValueError("duplicate projection event ID")
        events[event.event_id] = event
    parts = []
    for part in projection.parts:
        event = events.get(part.event_id)
        if event is None or event.event_hash != part.event_hash or event.trace_id != source.trace_id:
            raise ValueError("projection event/hash/trace mismatch")
        if source.session_id is not None and event.session_id is not None and source.session_id != event.session_id:
            raise ValueError("projection crosses known session boundary")
        if part.field == "tool_arguments":
            if not isinstance(event.payload, ToolRequest) or event.payload.arguments is None:
                raise ValueError("projection has no captured tool arguments")
            text = canonical_json(event.payload.arguments)
        else:
            if part.field == "model_response" and not isinstance(event.payload, ModelResponse):
                raise ValueError("model_response projection requires a model response")
            content = getattr(event.payload, "content", None)
            if not isinstance(content, Content) or content.text is None:
                raise ValueError("projection has no retained content")
            text = content.text
        parts.append(text)
    return (projection.separator or "").join(parts)


@dataclass(frozen=True)
class ActivationSidecar:
    """Load and verify a private local sensor for each explicit scoring operation.

    profile_sha256 must come from trusted experiment evidence/configuration, not be
    recomputed from untrusted input at scoring time. Per-call loading avoids stale
    cached profiles/identities and keeps the existing runtime implementation intact.
    """

    profile_path: str
    profile_sha256: str
    model: str
    device: str = "cpu"

    def __post_init__(self) -> None:
        _sha256(self.profile_sha256)
        for name in ("profile_path", "model", "device"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} is required")

    def score(self, source: SecurityEvent, projection: InputProjection, *,
              context: Iterable[SecurityEvent] = ()) -> SecurityEvent:
        """Return a predictive signal or explicit failure; never a permission.

        Invalid source contracts/configuration are programmer errors. Runtime
        dependency, load, identity, projection, capture and scoring errors become
        failure events with fixed error codes, never raw exception text/content.
        """
        source = SecurityEvent.from_json(source.to_json())
        projection = InputProjection.from_dict({
            "parts": [{"event_id": p.event_id, "event_hash": p.event_hash, "field": p.field} for p in projection.parts],
            "separator": projection.separator, "format_version": projection.format_version,
        })
        observed_at = utc_now()
        stage, code, input_hash = "projection", "invalid_projection", None
        try:
            text = project_input(source, projection, context)
            input_hash = sha256_bytes(text.encode("utf-8"))
            stage, code = "dependencies", "sidecar_unavailable"
            # Only this explicitly requested operation imports the white-box stack.
            from .model_identity import verify_identity
            from .monitor import observe
            from .profile import load_profile, ProfileIntegrityError
            from .runtime import load_model

            stage, code = "profile", "profile_load_failed"
            path = Path(self.profile_path)
            meta_path = path / "monitor_profile.json" if path.is_dir() else path
            actual_hash = sha256_file(meta_path)
            if actual_hash != self.profile_sha256:
                code = "profile_integrity_failed"
                raise ValueError("profile pin mismatch")
            try:
                profile = load_profile(meta_path)  # Existing probe hash check, JSON-only loading.
            except ProfileIntegrityError:
                code = "profile_integrity_failed"
                raise
            # Detect metadata changing during load as well as before it.
            if sha256_file(meta_path) != self.profile_sha256:
                code = "profile_integrity_failed"
                raise ValueError("profile changed during load")
            # Validate adapter-required metadata before expensive model loading.
            if profile.probe.layer != profile.layer or profile.meta["probe_type"] != profile.probe.probe_type:
                code = "profile_integrity_failed"
                raise ValueError("profile/probe structure mismatch")
            stage, code = "model", "model_load_failed"
            lm = load_model(self.model, device=self.device, dtype=profile.meta["model_dtype"], hash_weights=True)
            stage, code = "identity", "identity_verification_failed"
            if lm.identity.get("weights_fully_hashed") is not True or not any(
                item.get("is_weight") and item.get("sha256") for item in lm.identity.get("artifacts", [])
            ):
                raise ValueError("fully hashed local weight identity required")
            verify_identity(profile.model_identity_hash, lm.identity_hash)  # No mismatch override.
            stage, code = "observation", "observation_failed"
            started_at = utc_now()
            observation = observe(lm, profile, text, case_id=source.event_id, generate=False)
            if observation["identity_verified"] is not True:
                stage, code = "identity", "identity_verification_failed"
                raise ValueError("observation identity not verified")
            stage, code = "evidence", "evidence_failed"
            timing = ("POST_REQUEST" if source.event_type in (EventType.TOOL_REQUEST, EventType.MEMORY_REQUEST, EventType.DELEGATION_REQUEST)
                      else "POST_RESPONSE" if source.event_type is EventType.MODEL_RESPONSE else "POST_SOURCE_OBSERVATION")
            details = SidecarDetails(
                evidence_version="1.0", profile_artifact_sha256=self.profile_sha256,
                profile_tool_version=profile.meta["tool_version"], probe_type=profile.probe.probe_type,
                positive_label=observation["positive_label"], identity_verified=True, weights_fully_hashed=True,
                triggered=observation["triggered"], layer=observation["layer"], token_strategy=observation["token_strategy"],
                token_window=tuple(observation["token_position_or_window"]), input_projection=projection,
                input_sha256=input_hash, source_event_hash=source.event_hash, source_observed_at=observed_at,
                scoring_started_at=started_at, hosted_timing=timing, profile_evidence=profile.meta["evidence_state"],
            )
            payload = SidecarSignal(
                detector_id="forge-local-activation-probe", detector_version=__version__,
                subject_event_id=source.event_id, score_name=observation["positive_label"],
                score=observation["score"], threshold=observation["threshold"], measured_at=observation["timestamp"],
                evidence_state=profile.meta["evidence_state"]["state"], limitations=SIDECAR_LIMITATIONS,
                profile_id=profile.meta["profile_id"], probe_artifact_sha256=profile.meta["probe_artifact_sha256"],
                model_identity_hash=observation["model_identity_hash"],
                profile_model_identity_hash=observation["profile_model_identity_hash"], details=details,
            )
            return self._event(source, payload, tuple(sorted({part.event_id for part in projection.parts})))
        except Exception:
            # Do not catch process termination (KeyboardInterrupt/SystemExit).
            failure = SidecarFailure(source.event_id, source.event_hash, self.profile_sha256,
                                     stage, code, projection, input_hash)
            return self._event(source, failure, ())

    @staticmethod
    def _event(source: SecurityEvent, payload: SidecarSignal | SidecarFailure, inputs: tuple[str, ...]) -> SecurityEvent:
        success = isinstance(payload, SidecarSignal)
        return SecurityEvent(
            schema_version="1.2", event_id=new_id("sidecar"), trace_id=source.trace_id,
            session_id=source.session_id, timestamp=payload.measured_at if success else utc_now(),
            event_type="sidecar_signal" if success else "sidecar_failure", source_type="local_sensor",
            # No hosted provider/model identifier is copied onto the local sensor.
            provenance=Provenance("unknown", "forge-activation-sidecar", "application", "local-sidecar-input-projection"),
            capture_limitations={
                "local_hidden_states": CaptureLimitation("captured" if success else "unknown",
                    "local input-only capture; arrays not retained" if success else "no usable activation evidence; sidecar operation failed"),
                "hosted_hidden_states": CaptureLimitation("not_captured", "sidecar does not inspect hosted internals"),
            },
            payload=payload, parent_event_id=source.event_id,
            related_event_ids=tuple(eid for eid in inputs if eid != source.event_id),
        )

    def record(self, monitor: "HostedEventMonitor", source_event_id: str, projection: InputProjection) -> SecurityEvent:
        """Explicit optional bridge: score retained monitor events and ingest evidence.

        Source must already exist. Projection/runtime failures are ingested as gaps;
        invalid host linkage/configuration is not silently swallowed.
        """
        events = {event.event_id: event for event in monitor.events()}
        if source_event_id not in events:
            raise ValueError("sidecar source event is not in the hosted monitor")
        selected = {part.event_id for part in projection.parts} - {source_event_id}
        result = self.score(events[source_event_id], projection,
                            context=[events[eid] for eid in sorted(selected) if eid in events])
        monitor.ingest(result)
        return result
