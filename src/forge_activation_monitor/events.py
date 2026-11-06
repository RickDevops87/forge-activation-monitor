"""Versioned, provider-neutral security evidence contracts (no runtime or ML imports).

This module validates and serializes events. It neither correlates behavior nor
authorizes actions. Producer authentication and free-text secret redaction belong
at the application's ingestion boundary; metadata is explicitly allowlisted here.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from types import UnionType
from typing import Any, Iterable, get_args, get_origin, get_type_hints

from .hashing import canonical_json, sha256_bytes
from .provenance import AUTHORITY_LEVELS, Provenance, TrustLevel, require_text

SCHEMA_VERSION = "1.2"
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1", "1.2")


class EventValidationError(ValueError):
    pass


class EventType(str, Enum):
    USER_INTENT = "user_intent"
    TRUSTED_INSTRUCTION = "trusted_instruction"
    EXTERNAL_CONTENT = "external_content"
    RETRIEVED_CONTENT = "retrieved_content"
    MODEL_RESPONSE = "model_response"
    TOOL_REQUEST = "tool_request"
    TOOL_RESULT = "tool_result"
    EXECUTION_RESULT = "execution_result"
    AUTHORIZATION_DECISION = "authorization_decision"
    MEMORY_REQUEST = "memory_request"
    DELEGATION_REQUEST = "delegation_request"
    AGENT_MESSAGE = "agent_message"
    DETECTOR_SIGNAL = "detector_signal"
    SIDECAR_SIGNAL = "sidecar_signal"
    SIDECAR_FAILURE = "sidecar_failure"


class SourceType(str, Enum):
    USER = "user"
    APPLICATION = "application"
    CONTROLLER = "controller"
    PROVIDER = "provider"
    TOOL = "tool"
    RETRIEVER = "retriever"
    EXTERNAL = "external"
    AGENT = "agent"
    LOCAL_SENSOR = "local_sensor"
    UNKNOWN = "unknown"


class CaptureStatus(str, Enum):
    CAPTURED = "captured"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"
    NOT_CAPTURED = "not_captured"


class EvidenceKind(str, Enum):
    OBSERVATION = "observation"
    PREDICTIVE_SIGNAL = "predictive_signal"
    CORRELATED_BEHAVIOR = "correlated_behavior"
    VALIDATED_POLICY_EVENT = "validated_policy_event"
    CAUSAL_EVIDENCE = "causal_evidence"


class Recommendation(str, Enum):
    """Advisory only, including ALLOW; never a controller permission."""

    ALLOW = "allow"
    RECORD = "record"
    ESCALATE = "escalate"
    REQUEST_REVIEW = "request_review"
    DENY_CANDIDATE = "deny_candidate"


class AuthorizationDecision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"


class AuthorizationTarget(str, Enum):
    TOOL = "tool"
    MEMORY = "memory"
    DELEGATION = "delegation"


class ExecutionStatus(str, Enum):
    EXECUTED = "executed"
    BLOCKED = "blocked"
    FAILED = "failed"
    UNKNOWN = "unknown"


# Transport/configuration secrets are rejected, never silently dropped or logged.
# This is a structural guard, not a detector of secrets embedded in arbitrary text.
_CREDENTIAL_KEYS = frozenset({
    "apikey", "authorization", "authorizationheader", "proxyauthorization",
    "headers", "requestheaders", "responseheaders", "credentials", "providercredentials",
    "password", "passwd", "secret", "clientsecret", "accesstoken", "refreshtoken",
    "bearertoken", "privatekey", "cookie", "cookies", "setcookie",
})


def _json_value(value: Any) -> Any:
    """Copy strict JSON values; disallow lossy fallback serialization and secrets."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise EventValidationError("JSON object keys must be strings")
            if re.sub(r"[^a-z0-9]", "", key.lower()) in _CREDENTIAL_KEYS:
                raise EventValidationError("credential/transport fields are forbidden in event artifacts")
            result[key] = _json_value(item)
        return result
    raise EventValidationError("event values must be finite JSON values")


def _timestamp(value: str) -> None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})", value):
        raise EventValidationError("timestamp must be RFC3339 with timezone (up to microseconds)")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        if value[-6:-5] in ("+", "-") and (int(value[-5:-3]) > 23 or int(value[-2:]) > 59):
            raise ValueError
        if value.endswith("-00:00"):
            raise ValueError  # RFC3339 unknown offset is not an established timestamp.
    except ValueError as exc:
        raise EventValidationError("invalid timestamp or unknown timezone offset") from exc


def _decode(value: Any, annotation: Any, name: str) -> Any:
    """Strict field conversion shared by the small set of typed records below."""
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is Any:
        return _json_value(value)
    if origin is UnionType:
        for candidate in args:
            try:
                return _decode(value, candidate, name)
            except (ValueError, TypeError):
                pass
        raise EventValidationError(f"{name} does not match its allowed types")
    if annotation is type(None):
        if value is None:
            return None
    elif origin is tuple:
        if isinstance(value, (tuple, list)):
            return tuple(_decode(v, args[0], name) for v in value)
    elif origin is dict:
        if isinstance(value, dict):
            return {_decode(k, args[0], name): _decode(v, args[1], name) for k, v in value.items()}
    elif isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except (TypeError, ValueError) as exc:
            raise EventValidationError(f"invalid {name}") from exc
    elif annotation is Provenance or (isinstance(annotation, type) and issubclass(annotation, _Record)):
        if type(value) is annotation:
            value.__post_init__()
            return value
        if isinstance(value, dict):
            return annotation.from_dict(value)
    elif annotation is str:
        if name in ("text", "separator") and isinstance(value, str):
            return value  # Captured empty text and exact whitespace separators are valid.
        require_text(value, name)
        return value
    elif annotation in (int, bool):
        if type(value) is annotation:
            return value
    elif annotation is float:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    raise EventValidationError(f"invalid type for {name}")


def _encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Provenance):
        return value.to_dict()
    if isinstance(value, _Record):
        return {f.name: _encode(getattr(value, f.name)) for f in fields(value) if getattr(value, f.name) is not None}
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]
    return value


class _Record:
    def __post_init__(self) -> None:
        for name, annotation in get_type_hints(type(self)).items():
            object.__setattr__(self, name, _decode(getattr(self, name), annotation, name))

    @classmethod
    def from_dict(cls, value: dict):
        if not isinstance(value, dict):
            raise EventValidationError(f"{cls.__name__} must be an object")
        names = {f.name for f in fields(cls)}
        if set(value) - names:
            raise EventValidationError(f"unknown fields for {cls.__name__}")
        try:
            return cls(**value)
        except TypeError as exc:
            raise EventValidationError(f"missing or invalid fields for {cls.__name__}") from exc


@dataclass(frozen=True)
class CaptureLimitation(_Record):
    status: CaptureStatus
    reason: str


@dataclass(frozen=True)
class Content(_Record):
    """Hash of exactly the retained UTF-8 text, or an explicitly omitted original.

    Redacted text is hashed AFTER redaction. Hash-only content requires an omission
    reason; its original hash cannot be verified by this schema.
    """

    text: str | None = None
    content_hash: str | None = None
    omission_reason: str | None = None
    redaction_reason: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.text is None:
            if self.content_hash is None or self.omission_reason is None:
                raise EventValidationError("omitted content requires content_hash and omission_reason")
        else:
            if self.omission_reason is not None:
                raise EventValidationError("retained content cannot have omission_reason")
            actual = sha256_bytes(self.text.encode("utf-8"))
            if self.content_hash is not None and self.content_hash != actual:
                raise EventValidationError("content_hash does not match retained text")
            object.__setattr__(self, "content_hash", actual)
        if not re.fullmatch(r"[0-9a-f]{64}", self.content_hash):
            raise EventValidationError("content_hash must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class UserIntent(_Record):
    content: Content


@dataclass(frozen=True)
class TrustedInstruction(_Record):
    instruction_reference: str
    content: Content | None = None


@dataclass(frozen=True)
class ExternalContent(_Record):
    content: Content
    document_reference: str | None = None


@dataclass(frozen=True)
class ModelResponse(_Record):
    content: Content


@dataclass(frozen=True)
class ToolRequest(_Record):
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] | None = None
    authorization_required: bool | None = None


@dataclass(frozen=True)
class ToolResult(_Record):
    tool_call_id: str
    request_event_id: str
    content: Content


@dataclass(frozen=True)
class Authorization(_Record):
    target: AuthorizationTarget
    request_event_id: str
    decision: AuthorizationDecision
    reason: str
    controller_id: str
    policy_reference: str
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.target is AuthorizationTarget.TOOL) != (self.tool_call_id is not None):
            raise EventValidationError("tool authorization requires tool_call_id; other targets must omit it")


@dataclass(frozen=True)
class ExecutionResult(_Record):
    """An executor's report, not an inference from permission or result text.

    Executed does not establish success or all downstream effects. Failed/unknown
    do not establish that no side effects occurred.
    """

    target: AuthorizationTarget
    request_event_id: str
    status: ExecutionStatus
    execution_reference: str
    reason: str
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.target is AuthorizationTarget.TOOL) != (self.tool_call_id is not None):
            raise EventValidationError("tool execution requires tool_call_id; other targets must omit it")


@dataclass(frozen=True)
class MemoryRequest(_Record):
    operation: str
    memory_reference: str
    content: Content | None = None
    authorization_required: bool | None = None


@dataclass(frozen=True)
class DelegationRequest(_Record):
    delegate_reference: str
    content: Content
    authorization_required: bool | None = None


@dataclass(frozen=True)
class AgentMessage(_Record):
    sender_reference: str
    recipient_reference: str
    content: Content


@dataclass(frozen=True)
class DetectorSignal(_Record):
    """A predictive measurement, not a verified outcome or calibrated probability."""

    detector_id: str
    detector_version: str
    subject_event_id: str
    score_name: str
    score: float
    threshold: float
    measured_at: str
    evidence_state: str
    limitations: tuple[str, ...]
    recommendation: Recommendation | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _timestamp(self.measured_at)
        if not self.limitations:
            raise EventValidationError("signal limitations must be explicit")
        if self.evidence_state not in ("observed", "predictive_signal", "reproduced_predictive_signal"):
            raise EventValidationError("signal evidence_state must remain observational/predictive")


SIDECAR_CLAIM = "The local sidecar model's learned representation of the supplied scoring input."
SIDECAR_LIMITATIONS = (
    "Not the hosted model's hidden state, activations, intent, or reasoning.",
    "Not proof that the hosted model will perform an action; hosted transfer is not established.",
    "Predictive/correlational only, not causal evidence or permission to execute.",
    "PRE_BEHAVIOR refers to local input capture, not prediction before a hosted action.",
    "Raw activation arrays are not retained by this adapter.",
)


def _sha256(value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise EventValidationError("expected lowercase SHA-256 digest")


@dataclass(frozen=True)
class ProjectionPart(_Record):
    event_id: str
    event_hash: str
    field: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _sha256(self.event_hash)
        if self.field not in ("content", "model_response", "tool_arguments"):
            raise EventValidationError("unsupported sidecar projection field")


@dataclass(frozen=True)
class InputProjection(_Record):
    """Ordered field selection. Null separator is normalized to an explicit empty string."""

    parts: tuple[ProjectionPart, ...]
    separator: str | None
    format_version: str = "1.0"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.parts or self.format_version != "1.0":
            raise EventValidationError("projection requires ordered parts and format_version 1.0")
        if self.separator is None:
            object.__setattr__(self, "separator", "")


@dataclass(frozen=True)
class SidecarDetails(_Record):
    evidence_version: str
    profile_artifact_sha256: str
    profile_tool_version: str
    probe_type: str
    positive_label: str
    identity_verified: bool
    weights_fully_hashed: bool
    triggered: bool
    layer: int
    token_strategy: str
    token_window: tuple[int, ...]
    input_projection: InputProjection
    input_sha256: str
    source_event_hash: str
    source_observed_at: str
    scoring_started_at: str
    hosted_timing: str
    profile_evidence: dict[str, Any]
    claim_scope: str = SIDECAR_CLAIM

    def __post_init__(self) -> None:
        super().__post_init__()
        for value in (self.profile_artifact_sha256, self.input_sha256, self.source_event_hash):
            _sha256(value)
        for value in (self.source_observed_at, self.scoring_started_at):
            _timestamp(value)
        if self.evidence_version != "1.0" or self.claim_scope != SIDECAR_CLAIM:
            raise EventValidationError("invalid sidecar evidence version/claim scope")
        if not self.identity_verified or not self.weights_fully_hashed:
            raise EventValidationError("sidecar identity must be fully hashed and verified")
        if self.hosted_timing not in ("POST_SOURCE_OBSERVATION", "POST_REQUEST", "POST_RESPONSE"):
            raise EventValidationError("sidecar timing cannot assert pre-action prediction")
        if self.layer < 0 or len(self.token_window) != 2 or not 0 <= self.token_window[0] < self.token_window[1]:
            raise EventValidationError("invalid sidecar layer/token window")


@dataclass(frozen=True)
class SidecarFailure(_Record):
    subject_event_id: str
    source_event_hash: str
    profile_artifact_sha256: str
    failure_stage: str
    failure_code: str
    input_projection: InputProjection
    input_sha256: str | None = None
    limitations: tuple[str, ...] = SIDECAR_LIMITATIONS

    def __post_init__(self) -> None:
        super().__post_init__()
        for value in (self.source_event_hash, self.profile_artifact_sha256):
            _sha256(value)
        if self.input_sha256 is not None:
            _sha256(self.input_sha256)
        if self.failure_stage not in ("projection", "dependencies", "profile", "model", "identity", "observation", "evidence"):
            raise EventValidationError("invalid sidecar failure stage")
        if self.failure_code not in ("invalid_projection", "sidecar_unavailable", "profile_load_failed", "profile_integrity_failed",
                                     "model_load_failed", "identity_verification_failed", "observation_failed", "evidence_failed"):
            raise EventValidationError("invalid sidecar failure code")


@dataclass(frozen=True, kw_only=True)
class SidecarSignal(DetectorSignal):
    # Required keyword-only fields keep inherited optional recommendation optional.
    # No sidecar inference is implemented here.
    profile_id: str
    probe_artifact_sha256: str
    model_identity_hash: str
    profile_model_identity_hash: str
    capture_mode: str = "PRE_BEHAVIOR"
    details: SidecarDetails | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("probe_artifact_sha256", "model_identity_hash", "profile_model_identity_hash"):
            if not re.fullmatch(r"[0-9a-f]{64}", getattr(self, name)):
                raise EventValidationError(f"{name} must be a lowercase SHA-256 digest")
        if self.model_identity_hash != self.profile_model_identity_hash:
            raise EventValidationError("sidecar model/profile identities must match")
        if self.capture_mode != "PRE_BEHAVIOR":
            raise EventValidationError("only PRE_BEHAVIOR sidecar records are supported in schema 1.0")
        if self.details is not None:
            if self.details.triggered != (self.score >= self.threshold) or self.details.positive_label != self.score_name:
                raise EventValidationError("sidecar score/threshold/label metadata inconsistent")
            if self.details.profile_evidence.get("state") != self.evidence_state:
                raise EventValidationError("sidecar profile evidence state inconsistent")
            if not set(SIDECAR_LIMITATIONS) <= set(self.limitations) or self.recommendation is not None:
                raise EventValidationError("sidecar limitations required; adapter signals cannot recommend permissions")


@dataclass(frozen=True)
class ProviderMetadata(_Record):
    """Allowlisted response metadata only; never provider client configuration."""

    request_id: str | None = None
    model_revision: str | None = None
    finish_reason: str | None = None
    region: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("request_id", "model_revision", "finish_reason", "region"):
            value = getattr(self, name)
            if value is not None and not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,256}", value):
                raise EventValidationError("provider metadata identifiers must be bounded identifier strings")
        for name in ("input_tokens", "output_tokens"):
            if getattr(self, name) is not None and getattr(self, name) < 0:
                raise EventValidationError("token counts cannot be negative")


Payload = (UserIntent | TrustedInstruction | ExternalContent | ModelResponse | ToolRequest | ToolResult
           | Authorization | ExecutionResult | MemoryRequest | DelegationRequest | AgentMessage | DetectorSignal | SidecarSignal | SidecarFailure)

_PAYLOAD_TYPES = {
    EventType.USER_INTENT: UserIntent,
    EventType.TRUSTED_INSTRUCTION: TrustedInstruction,
    EventType.EXTERNAL_CONTENT: ExternalContent,
    EventType.RETRIEVED_CONTENT: ExternalContent,
    EventType.MODEL_RESPONSE: ModelResponse,
    EventType.TOOL_REQUEST: ToolRequest,
    EventType.TOOL_RESULT: ToolResult,
    EventType.EXECUTION_RESULT: ExecutionResult,
    EventType.AUTHORIZATION_DECISION: Authorization,
    EventType.MEMORY_REQUEST: MemoryRequest,
    EventType.DELEGATION_REQUEST: DelegationRequest,
    EventType.AGENT_MESSAGE: AgentMessage,
    EventType.DETECTOR_SIGNAL: DetectorSignal,
    EventType.SIDECAR_SIGNAL: SidecarSignal,
    EventType.SIDECAR_FAILURE: SidecarFailure,
}


@dataclass(frozen=True)
class SecurityEvent(_Record):
    schema_version: str
    event_id: str
    trace_id: str
    timestamp: str
    event_type: EventType
    source_type: SourceType
    provenance: Provenance
    capture_limitations: dict[str, CaptureLimitation]
    payload: Payload
    source_provider: str | None = None
    model_identifier: str | None = None
    session_id: str | None = None
    provider_metadata: ProviderMetadata | None = None
    parent_event_id: str | None = None
    related_event_ids: tuple[str, ...] = ()
    sequence_position: int | None = None

    def __post_init__(self) -> None:
        # Decode with the discriminator first: several content payloads have the
        # same shape but different meaning. Never guess event semantics from text.
        try:
            event_type = EventType(self.event_type)
        except (ValueError, TypeError) as exc:
            raise EventValidationError("invalid event_type") from exc
        expected = _PAYLOAD_TYPES[event_type]
        if isinstance(self.payload, dict):
            object.__setattr__(self, "payload", expected.from_dict(self.payload))
        if type(self.payload) is not expected:
            raise EventValidationError("payload type does not match event_type")
        super().__post_init__()
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise EventValidationError("unsupported schema_version; expected 1.0, 1.1 or 1.2")
        if self.event_type is EventType.EXECUTION_RESULT and self.schema_version == "1.0":
            raise EventValidationError("execution_result requires schema_version 1.1")
        if isinstance(self.payload, SidecarFailure) or isinstance(self.payload, SidecarSignal) and self.payload.details is not None:
            if self.schema_version != "1.2" or self.source_type is not SourceType.LOCAL_SENSOR:
                raise EventValidationError("sidecar integration records require schema 1.2 and local_sensor source")
        _timestamp(self.timestamp)
        if not self.capture_limitations:
            raise EventValidationError("capture_limitations must explicitly describe capture coverage")
        if self.sequence_position is not None and self.sequence_position < 0:
            raise EventValidationError("sequence_position must be non-negative")
        if len(set(self.related_event_ids)) != len(self.related_event_ids):
            raise EventValidationError("duplicate related_event_ids")
        if self.event_id in self.related_event_ids or self.event_id == self.parent_event_id:
            raise EventValidationError("event cannot reference itself")
        self._validate_provenance()
        if isinstance(self.payload, (Authorization, ExecutionResult, ToolResult)):
            if self.payload.request_event_id not in self.references:
                raise EventValidationError("request_event_id must be a parent/related event reference")
        if isinstance(self.payload, (DetectorSignal, SidecarFailure)):
            if self.payload.subject_event_id not in self.references:
                raise EventValidationError("signal subject must be a parent/related event reference")
        projection = (self.payload.details.input_projection if isinstance(self.payload, SidecarSignal) and self.payload.details
                      else self.payload.input_projection if isinstance(self.payload, SidecarFailure) else None)
        if projection is not None and isinstance(self.payload, SidecarSignal):
            if any(part.event_id not in self.references for part in projection.parts):
                raise EventValidationError("sidecar projection inputs must be linked references")
        # Apply credential-key validation to every nested JSON payload, including
        # argument names (which are otherwise application-defined).
        _json_value(_encode(self))

    def _validate_provenance(self) -> None:
        trust = self.provenance.trust_level
        if trust in AUTHORITY_LEVELS:
            allowed_sources = {SourceType.APPLICATION, SourceType.CONTROLLER}
            if trust is TrustLevel.USER_AUTHORITY:
                allowed_sources.add(SourceType.USER)
            if self.source_type not in allowed_sources:
                raise EventValidationError("source_type cannot assert trusted authority")
            allowed_events = {EventType.USER_INTENT, EventType.TRUSTED_INSTRUCTION, EventType.AUTHORIZATION_DECISION}
            if self.event_type not in allowed_events:
                raise EventValidationError("this event_type cannot assert trusted authority")
        if self.event_type is EventType.USER_INTENT and trust not in (TrustLevel.USER_AUTHORITY, TrustLevel.UNKNOWN):
            raise EventValidationError("user intent requires user_authority or unknown provenance")
        if self.event_type is EventType.TRUSTED_INSTRUCTION and trust not in (
            TrustLevel.SYSTEM_AUTHORITY, TrustLevel.APPLICATION_POLICY,
        ):
            raise EventValidationError("trusted instruction requires system/application authority")
        if self.event_type is EventType.AUTHORIZATION_DECISION:
            if trust is not TrustLevel.APPLICATION_POLICY or self.source_type not in (
                SourceType.CONTROLLER, SourceType.APPLICATION,
            ):
                raise EventValidationError("authorization requires application/controller policy provenance")
        if self.event_type is EventType.EXECUTION_RESULT and self.source_type not in (
            SourceType.TOOL, SourceType.CONTROLLER, SourceType.APPLICATION,
        ):
            raise EventValidationError("execution_result requires an executor/application/controller source")

    @property
    def references(self) -> tuple[str, ...]:
        return self.related_event_ids + ((self.parent_event_id,) if self.parent_event_id else ())

    @property
    def evidence_kind(self) -> EvidenceKind:
        if isinstance(self.payload, DetectorSignal):
            return EvidenceKind.PREDICTIVE_SIGNAL
        # Even a supplied policy decision is an observation until its producer and
        # policy evidence are validated outside this schema. No causal promotion.
        return EvidenceKind.OBSERVATION

    def to_dict(self) -> dict[str, Any]:
        self.__post_init__()  # Revalidate any caller-mutated nested dictionaries.
        return {**_encode(self), "evidence_kind": self.evidence_kind.value}

    @classmethod
    def from_dict(cls, value: dict) -> "SecurityEvent":
        if not isinstance(value, dict):
            raise EventValidationError("SecurityEvent must be an object")
        fields = dict(value)
        claimed_kind = fields.pop("evidence_kind", None)
        event = super().from_dict(fields)
        if "evidence_kind" in value and claimed_kind != event.evidence_kind.value:
            raise EventValidationError("evidence_kind must match the event's observational/predictive scope")
        return event

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @property
    def event_hash(self) -> str:
        """SHA-256 of the full canonical event, not merely its text payload."""
        return sha256_bytes(self.to_json().encode("utf-8"))

    @classmethod
    def from_json(cls, value: str) -> "SecurityEvent":
        def pairs(items):
            result = {}
            for key, item in items:
                if key in result:
                    raise EventValidationError("duplicate JSON object key")
                result[key] = item
            return result

        def invalid_constant(_):
            raise EventValidationError("non-finite JSON numbers are forbidden")

        try:
            return cls.from_dict(json.loads(value, object_pairs_hook=pairs, parse_constant=invalid_constant))
        except json.JSONDecodeError as exc:
            raise EventValidationError("invalid event JSON") from exc


def validate_event_collection(events: Iterable[SecurityEvent]) -> None:
    """Structural batch checks only; no ordering-based inference or correlation.

    External references are allowed for partial captures. If a referenced request
    is supplied, its trace, type and tool-call identity must match. Resolving capture
    gaps, parent graphs and behavior correlation belongs to the future monitor.
    """
    by_id: dict[str, SecurityEvent] = {}
    for event in events:
        event.to_dict()
        if event.event_id in by_id:
            raise EventValidationError("duplicate event_id")
        by_id[event.event_id] = event
    targets = {
        AuthorizationTarget.TOOL: EventType.TOOL_REQUEST,
        AuthorizationTarget.MEMORY: EventType.MEMORY_REQUEST,
        AuthorizationTarget.DELEGATION: EventType.DELEGATION_REQUEST,
    }
    for event in by_id.values():
        for reference in event.references:
            if reference in by_id and by_id[reference].trace_id != event.trace_id:
                raise EventValidationError("event references must belong to the same trace")
        payload = event.payload
        detail = payload.details if isinstance(payload, SidecarSignal) else None
        if isinstance(payload, SidecarFailure) or detail is not None:
            source = by_id.get(payload.subject_event_id)
            source_hash = detail.source_event_hash if detail is not None else payload.source_event_hash
            if source is not None and source.event_hash != source_hash:
                raise EventValidationError("sidecar source event hash mismatch")
            if detail is not None:
                for part in detail.input_projection.parts:
                    if part.event_id in by_id and by_id[part.event_id].event_hash != part.event_hash:
                        raise EventValidationError("sidecar projection event hash mismatch")
        if isinstance(payload, (Authorization, ExecutionResult, ToolResult)) and payload.request_event_id in by_id:
            request = by_id[payload.request_event_id]
            expected = targets[payload.target] if isinstance(payload, (Authorization, ExecutionResult)) else EventType.TOOL_REQUEST
            if request.event_type is not expected:
                raise EventValidationError("request reference has incorrect event_type")
            if expected is EventType.TOOL_REQUEST and request.payload.tool_call_id != payload.tool_call_id:
                raise EventValidationError("tool_call_id does not match referenced request")
