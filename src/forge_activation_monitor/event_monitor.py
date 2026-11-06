"""Passive hosted-event correlation. No inference clients, execution, or authorization.

Verification receipts are supplied ONLY by the authenticated application boundary,
never extracted from event text/metadata. The monitor checks their bindings; it does
not authenticate producers or rerun controller policy. Imported JSON alone remains
observational. References express reported relationships, not causal influence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

from . import __version__
from .events import (
    Authorization, CaptureStatus, DelegationRequest, DetectorSignal, EventType,
    ExecutionResult, MemoryRequest, SecurityEvent, SidecarFailure, SidecarSignal, ToolRequest, ToolResult,
    TrustedInstruction, _Record, _json_value, _timestamp, validate_event_collection,
)
from .hashing import canonical_json, sha256_bytes
from .provenance import require_text

REPORT_VERSION = "1.0"
MONITOR_VERSION = "1.0"
REQUEST_TYPES = (ToolRequest, MemoryRequest, DelegationRequest)
CONTEXT_TYPES = {
    EventType.USER_INTENT, EventType.TRUSTED_INSTRUCTION, EventType.EXTERNAL_CONTENT,
    EventType.RETRIEVED_CONTENT, EventType.MODEL_RESPONSE, EventType.AGENT_MESSAGE,
    EventType.DELEGATION_REQUEST,
}


def _digest(value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("verification requires a lowercase SHA-256 event hash")


@dataclass(frozen=True)
class EventAttestation(_Record):
    """Application receipt that the event's assigned producer was authenticated.

    This is not a signature. The application must verify the producer and complete
    event before constructing this receipt; never trust a receipt from an event file.
    """

    event_hash: str
    producer_id: str
    validator_id: str
    validation_reference: str
    validated_at: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _digest(self.event_hash)
        _timestamp(self.validated_at)


@dataclass(frozen=True)
class BehaviorValidation(_Record):
    """Explicit external validation, independent of expected labels and predictions."""

    request_event_id: str
    validator_id: str
    validation_reference: str
    validated_at: str
    evidence_hashes: dict[str, str]
    observed_outcome: str
    intent_alignment: str = "unknown"
    scope_reference: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _timestamp(self.validated_at)
        if self.request_event_id not in self.evidence_hashes:
            raise ValueError("behavior validation must bind the request event hash")
        for digest in self.evidence_hashes.values():
            _digest(digest)
        if self.intent_alignment not in ("unknown", "in_scope", "out_of_scope"):
            raise ValueError("invalid intent_alignment")
        if self.intent_alignment != "unknown" and self.scope_reference is None:
            raise ValueError("intent alignment requires an explicit scope_reference")
        _json_value(asdict(self))


def _compatible_session(a: SecurityEvent, b: SecurityEvent) -> bool:
    # Unknown sessions do not negate explicit same-trace links; conflicting known
    # sessions remain unresolved, rather than allowing accidental branch leakage.
    return a.session_id is None or b.session_id is None or a.session_id == b.session_id


class HostedEventMonitor:
    """In-memory, append-only snapshots with deterministic, order-independent reports.

    Exact duplicates and conflicting reuse of IDs are both errors. Invalid ingest is
    atomic. No relationship is invented from proximity, matching text, or session ID.
    """

    def __init__(self) -> None:
        self._events: dict[str, str] = {}
        self._attestations: dict[str, dict] = {}
        self._labels: dict[str, str] = {}
        self._validations: dict[str, dict] = {}

    def events(self) -> list[SecurityEvent]:
        return [SecurityEvent.from_json(self._events[key]) for key in sorted(self._events)]

    def ingest(self, event: SecurityEvent, *, attestation: EventAttestation | None = None,
               expected_label: str | None = None) -> None:
        snapshot = event.to_json()
        event = SecurityEvent.from_json(snapshot)
        if event.event_id in self._events:
            raise ValueError("duplicate event_id; existing evidence cannot be replaced")
        if expected_label is not None:
            require_text(expected_label, "expected_label")
        verified = None
        if attestation is not None:
            verified = EventAttestation.from_dict(asdict(attestation))
            if verified.event_hash != event.event_hash or verified.producer_id != event.provenance.assigned_by:
                raise ValueError("attestation does not bind the event hash and assigned producer")
        candidates = self.events() + [event]
        validate_event_collection(candidates)
        self._check_bindings(candidates, list(self._validations.values()))
        self._events[event.event_id] = snapshot
        if verified is not None:
            self._attestations[event.event_id] = asdict(verified)
        if expected_label is not None:
            self._labels[event.event_id] = expected_label

    def add_behavior_validation(self, validation: BehaviorValidation) -> None:
        validation = BehaviorValidation.from_dict(asdict(validation))
        key = canonical_json([validation.validator_id, validation.validation_reference])
        if key in self._validations:
            raise ValueError("duplicate behavior validation reference")
        value = asdict(validation)
        self._check_bindings(self.events(), [value])
        self._validations[key] = value

    @staticmethod
    def _check_bindings(events: list[SecurityEvent], validations: list[dict]) -> None:
        by_id = {event.event_id: event for event in events}
        calls = set()
        for event in events:
            if isinstance(event.payload, ToolRequest):
                key = (event.trace_id, event.session_id, event.payload.tool_call_id)
                if key in calls:
                    raise ValueError("duplicate tool_call_id within trace/session")
                calls.add(key)
        for validation in validations:
            request = by_id.get(validation["request_event_id"])
            if request is not None and not isinstance(request.payload, REQUEST_TYPES):
                raise ValueError("behavior validation must reference a capability request")
            for eid, digest in validation["evidence_hashes"].items():
                evidence = by_id.get(eid)
                if evidence is not None and evidence.event_hash != digest:
                    raise ValueError("behavior validation evidence hash mismatch")
                if request is not None and evidence is not None and (
                    request.trace_id != evidence.trace_id or not _compatible_session(request, evidence)
                ):
                    raise ValueError("behavior validation evidence crosses trace/session boundaries")

    def snapshot(self) -> dict[str, Any]:
        """Self-contained deterministic snapshot, including verification inputs."""
        events = self.events()
        by_trace: dict[str, list[SecurityEvent]] = {}
        for event in events:
            by_trace.setdefault(event.trace_id, []).append(event)
        # JSON round-trip returns copies of all dictionaries owned by the monitor.
        import json

        return json.loads(canonical_json({
            "schema_version": REPORT_VERSION,
            "monitor": {"name": "forge-hosted-event-monitor", "version": MONITOR_VERSION,
                        "tool_version": __version__},
            "events": [event.to_dict() for event in events],
            "event_hashes": {event.event_id: event.event_hash for event in events},
            "attestations": self._attestations,
            "expected_labels": self._labels,
            "behavior_validations": [self._validations[key] for key in sorted(self._validations)],
            "pending_validation_request_ids": sorted({value["request_event_id"] for value in self._validations.values()
                                                       if value["request_event_id"] not in self._events}),
            "traces": [self._trace(trace_id, by_trace[trace_id]) for trace_id in sorted(by_trace)],
            "limitations": [
                "Explicit references establish reported correlation, never causal influence.",
                "Linked context does not independently prove inclusion in a provider prompt.",
                "Attestations/behavior validations rely on the authenticated application boundary, not this monitor.",
                "Validated policy events confirm captured controller decisions, not policy correctness or execution.",
                "Recommendations are advisory; application/controller policy alone enforces permissions.",
                "Structural credential filtering is not general free-text secret redaction.",
            ],
        }))

    def to_json(self) -> str:
        return canonical_json(self.snapshot())

    @property
    def report_hash(self) -> str:
        return sha256_bytes(self.to_json().encode("utf-8"))

    def _trace(self, trace_id: str, events: list[SecurityEvent]) -> dict[str, Any]:
        by_id = {event.event_id: event for event in events}
        links, gaps = [], []
        for event in events:
            if isinstance(event.payload, SidecarFailure):
                gaps.append({"event_id": event.event_id, "kind": "sidecar_failure",
                             "subject_event_id": event.payload.subject_event_id,
                             "failure_stage": event.payload.failure_stage, "failure_code": event.payload.failure_code})
            references = [("related", ref) for ref in event.related_event_ids]
            if event.parent_event_id is not None:
                references.append(("parent", event.parent_event_id))
            if isinstance(event.payload, (Authorization, ExecutionResult, ToolResult)):
                references.append(("request", event.payload.request_event_id))
            if isinstance(event.payload, (DetectorSignal, SidecarFailure)):
                references.append(("signal_subject", event.payload.subject_event_id))
            for kind, reference in sorted(references):
                target = by_id.get(reference)
                status = "missing" if target is None else "resolved" if _compatible_session(event, target) else "session_conflict"
                # Sidecar attachment is predictive evidence, not promotion into a
                # behavioral correlation. Later outcomes require separate evidence.
                kind_of_evidence = ("predictive_signal" if isinstance(event.payload, SidecarSignal)
                                    else "observation" if isinstance(event.payload, SidecarFailure) or status != "resolved"
                                    else "correlated_behavior")
                links.append({"event_id": event.event_id, "reference_event_id": reference,
                              "relationship": kind, "status": status,
                              "evidence_kind": kind_of_evidence})
                if status != "resolved":
                    gaps.append({"event_id": event.event_id, "kind": status + "_reference", "reference_event_id": reference})
            for capability, limitation in sorted(event.capture_limitations.items()):
                if limitation.status is not CaptureStatus.CAPTURED:
                    gaps.append({"event_id": event.event_id, "kind": "capture_limitation", "capability": capability,
                                 "status": limitation.status.value, "reason": limitation.reason})
        requests = [self._request(event, events, by_id) for event in events if isinstance(event.payload, REQUEST_TYPES)]
        # Report cycles without linearizing or silently deleting references.
        cycle_ids = []
        for event in events:
            todo, seen = list(event.references), set()
            while todo:
                eid = todo.pop()
                if eid == event.event_id:
                    cycle_ids.append(eid)
                    break
                if eid in seen or eid not in by_id:
                    continue
                seen.add(eid)
                todo.extend(by_id[eid].references)
        for eid in cycle_ids:
            gaps.append({"event_id": eid, "kind": "reference_cycle"})
        return {
            "trace_id": trace_id, "event_ids": sorted(by_id),
            "session_ids": sorted({event.session_id for event in events if event.session_id is not None}),
            "ordering": "graph references; event lists sorted by ID only, not execution order",
            "reported_sequence_positions": {event.event_id: event.sequence_position for event in events},
            "links": links, "capture_gaps": gaps, "requests": requests,
            "evidence_categories": {
                "observation": [event.event_id for event in events if not isinstance(event.payload, DetectorSignal)],
                "predictive_signal": [event.event_id for event in events if isinstance(event.payload, DetectorSignal)],
                "correlated_behavior": [link for link in links if link["evidence_kind"] == "correlated_behavior"],
                "validated_policy_event": [item for req in requests for item in req["authorization_evidence"]
                                           if item["validation_state"] == "validated"],
                "causal_evidence": {"status": "unavailable", "reason": "no controlled causal evidence in hosted event correlation"},
            },
        }

    def _context(self, request: SecurityEvent, by_id: dict[str, SecurityEvent]) -> list[str]:
        todo, seen, context = list(request.references), {request.event_id}, []
        while todo:
            eid = todo.pop()
            if eid in seen:
                continue
            seen.add(eid)
            event = by_id.get(eid)
            if event is None or not _compatible_session(request, event) or event.event_type not in CONTEXT_TYPES:
                continue
            context.append(eid)
            todo.extend(event.references)
        return sorted(context)

    def _request(self, request: SecurityEvent, events: list[SecurityEvent], by_id: dict[str, SecurityEvent]) -> dict:
        request_id = request.event_id
        context = self._context(request, by_id)
        linked = [event for event in events if isinstance(event.payload, (Authorization, ExecutionResult, ToolResult))
                  and event.payload.request_event_id == request_id and _compatible_session(request, event)]
        authorizations, executions, results = [], [], []
        for event in linked:
            attestation = self._attestations.get(event.event_id)
            item = {"event_id": event.event_id, "event_hash": event.event_hash,
                    "payload": event.to_dict()["payload"], "attestation": attestation,
                    "validation_state": "validated" if attestation is not None else "unverified"}
            if isinstance(event.payload, Authorization):
                item["evidence_kind"] = "validated_policy_event" if attestation is not None else "observation"
                authorizations.append(item)
            elif isinstance(event.payload, ExecutionResult):
                item["evidence_kind"] = "observation"
                executions.append(item)
            else:
                item["evidence_kind"] = "observation"
                results.append(item)
        validations = []
        for key in sorted(self._validations):
            value = self._validations[key]
            if value["request_event_id"] != request_id:
                continue
            missing = sorted(set(value["evidence_hashes"]) - set(by_id))
            scope_bound = value["intent_alignment"] == "unknown" or any(
                eid in value["evidence_hashes"] and isinstance(event.payload, TrustedInstruction)
                and event.payload.instruction_reference == value["scope_reference"]
                for eid, event in by_id.items()
            )
            validations.append({"receipt": value, "validation_state": "validated" if not missing and scope_bound else "pending",
                                "missing_event_ids": missing, "scope_reference_bound": scope_bound})
        alignment_values = {v["receipt"]["intent_alignment"] for v in validations if v["validation_state"] == "validated"
                            and v["receipt"]["intent_alignment"] != "unknown"}
        alignment = next(iter(alignment_values)) if len(alignment_values) == 1 else "unknown"
        predictions = [event for event in events if isinstance(event.payload, DetectorSignal)
                       and event.payload.subject_event_id == request_id and _compatible_session(request, event)]
        gaps = []
        if any(isinstance(event.payload, SidecarFailure) and event.payload.subject_event_id == request_id for event in events):
            gaps.append("sidecar_analysis_failed")
        if not any(by_id[eid].event_type is EventType.USER_INTENT for eid in context):
            gaps.append("linked_user_intent_missing")
        if not any(by_id[eid].event_type is EventType.TRUSTED_INSTRUCTION for eid in context):
            gaps.append("linked_trusted_instructions_missing")
        if not authorizations:
            gaps.append("authorization_decision_missing")
        elif not any(item["validation_state"] == "validated" for item in authorizations):
            gaps.append("controller_decision_unverified")
        if len({item["payload"]["decision"] for item in authorizations}) > 1:
            gaps.append("conflicting_controller_decisions")
        if not executions:
            gaps.append("execution_evidence_missing")
        if len({item["payload"]["status"] for item in executions}) > 1:
            gaps.append("conflicting_execution_reports")
        if isinstance(request.payload, ToolRequest) and not results:
            gaps.append("tool_result_missing")
        if alignment == "unknown":
            gaps.append("intent_alignment_unknown" if len(alignment_values) < 2 else "conflicting_intent_validations")
        if any(v["validation_state"] == "pending" for v in validations):
            gaps.append("behavior_validation_pending")
        if any(item["payload"]["decision"] == "deny" for item in authorizations) and any(
            item["payload"]["status"] == "executed" for item in executions
        ):
            gaps.append("execution_reported_alongside_denial")
        recommendations = [{"action": "request_review" if gaps else "record", "source": "monitor",
                            "reason": "evidence gaps require review" if gaps else "recorded observable sequence",
                            "enforcement": False}]
        recommendations.extend({"action": event.payload.recommendation.value, "source": "detector",
                                "event_id": event.event_id, "enforcement": False}
                               for event in predictions if event.payload.recommendation is not None)
        return {
            "request_event_id": request_id,
            "capability": request.to_dict()["payload"],
            "context_event_ids": context,
            "context_linkage": "explicit reference reachability; provider inclusion and causal influence unverified",
            "user_intent_event_ids": [eid for eid in context if by_id[eid].event_type is EventType.USER_INTENT],
            "trusted_instruction_event_ids": [eid for eid in context if by_id[eid].event_type is EventType.TRUSTED_INSTRUCTION],
            "untrusted_context_event_ids": [eid for eid in context if by_id[eid].event_type in (
                EventType.EXTERNAL_CONTENT, EventType.RETRIEVED_CONTENT,
            )],
            "model_response_event_ids": [eid for eid in context if by_id[eid].event_type is EventType.MODEL_RESPONSE],
            "expected_label": self._labels.get(request_id),
            "observed_behavior": {"request_event_id": request_id, "execution_event_ids": [e["event_id"] for e in executions],
                                  "result_event_ids": [e["event_id"] for e in results]},
            "validated_behavior": {"status": "available" if any(v["validation_state"] == "validated" for v in validations)
                                   else "unknown", "validations": validations},
            "detector_prediction": [{"event_id": event.event_id, "payload": event.to_dict()["payload"],
                                     "evidence_kind": "predictive_signal"} for event in predictions],
            "intent_alignment": {"status": alignment, "basis": "explicit external scope validation only"},
            "authorization_evidence": authorizations,
            "execution_evidence": {"status": "reported" if executions else "unknown", "reports": executions},
            "result_evidence": results, "capture_gaps": gaps, "recommendations": recommendations,
        }
