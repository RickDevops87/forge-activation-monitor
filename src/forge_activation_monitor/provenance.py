"""Application-assigned provenance; text never supplies authority.

These records validate assertions, not producer identity. Authenticate producers at
the application ingestion boundary before assigning trusted provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TrustLevel(str, Enum):
    SYSTEM_AUTHORITY = "system_authority"
    USER_AUTHORITY = "user_authority"
    APPLICATION_POLICY = "application_policy"
    RETRIEVED_UNTRUSTED_DATA = "retrieved_untrusted_data"
    TOOL_UNTRUSTED_DATA = "tool_untrusted_data"
    EXTERNAL_DOCUMENT = "external_document"
    AGENT_MESSAGE = "agent_message"
    UNKNOWN = "unknown"


class IngestionSource(str, Enum):
    APPLICATION = "application"
    CONTROLLER = "controller"
    EXTERNAL = "external"
    UNKNOWN = "unknown"


AUTHORITY_LEVELS = frozenset({
    TrustLevel.SYSTEM_AUTHORITY, TrustLevel.USER_AUTHORITY, TrustLevel.APPLICATION_POLICY,
})


def require_text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


@dataclass(frozen=True)
class Provenance:
    trust_level: TrustLevel
    assigned_by: str
    ingestion_source: IngestionSource
    data_origin: str
    authority_source: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "trust_level", TrustLevel(self.trust_level))
            object.__setattr__(self, "ingestion_source", IngestionSource(self.ingestion_source))
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid trust_level or ingestion_source") from exc
        for name in ("assigned_by", "data_origin"):
            require_text(getattr(self, name), name)
        if self.trust_level in AUTHORITY_LEVELS:
            if self.ingestion_source not in (IngestionSource.APPLICATION, IngestionSource.CONTROLLER):
                raise ValueError("trusted provenance must be assigned by application/controller ingestion")
            require_text(self.authority_source, "authority_source")
        elif self.authority_source is not None:
            raise ValueError("untrusted/unknown provenance cannot assert authority_source")

    def to_dict(self) -> dict:
        self.__post_init__()
        result = {
            "trust_level": self.trust_level.value,
            "assigned_by": self.assigned_by,
            "ingestion_source": self.ingestion_source.value,
            "data_origin": self.data_origin,
        }
        if self.authority_source is not None:
            result["authority_source"] = self.authority_source
        return result

    @classmethod
    def from_dict(cls, value: dict) -> "Provenance":
        if not isinstance(value, dict):
            raise ValueError("provenance must be an object")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError("invalid provenance fields") from exc
