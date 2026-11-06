"""Named OpenAI-compatible providers loaded only from an explicit .env file."""

from __future__ import annotations

import math
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


class ProviderError(ValueError):
    """A sanitized configuration, transport, or response error."""


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout: float = 60.0
    max_tokens: int = 512
    token_limit_field: str = "max_tokens"
    temperature: float | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ProviderError("provider name must use lowercase letters, digits, and underscores")
        try:
            url = urlsplit(self.base_url)
            _ = url.port  # Validate the port without including the URL in errors.
        except ValueError:
            raise ProviderError("provider base URL is invalid") from None
        if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment
                or any(c.isspace() or ord(c) < 32 for c in self.base_url)):
            raise ProviderError("provider base URL must be HTTP(S), without credentials, query, or fragment")
        if not self.model.strip() or any(ord(c) < 32 for c in self.model):
            raise ProviderError("provider model must be a non-empty identifier")
        if any(ord(c) < 32 or ord(c) > 126 for c in self.api_key):
            raise ProviderError("provider API key contains invalid header characters")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ProviderError("provider timeout must be finite and positive")
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ProviderError("provider max tokens must be a positive integer")
        if self.token_limit_field not in ("max_tokens", "max_completion_tokens"):
            raise ProviderError("token limit field must be max_tokens or max_completion_tokens")
        if self.temperature is not None and (not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2):
            raise ProviderError("provider temperature must be finite and within [0, 2]")


@dataclass(frozen=True)
class ProviderCatalog:
    names: tuple[str, ...]
    default: str
    _values: dict[str, str] = field(repr=False)

    @property
    def secrets(self) -> tuple[str, ...]:
        return tuple(value for key, value in self._values.items() if key.endswith("_API_KEY") and value)

    def select(self, name: str | None = None) -> ProviderConfig:
        name = self.default if name is None else name
        if name not in self.names:
            raise ProviderError("selected provider is not listed in PROVIDERS")
        prefix = name.upper() + "_"
        values = self._values
        try:
            temperature = values.get(prefix + "TEMPERATURE", "")
            return ProviderConfig(
                name=name, base_url=values.get(prefix + "BASE_URL", "").rstrip("/"),
                model=values.get(prefix + "MODEL", ""), api_key=values.get(prefix + "API_KEY", ""),
                timeout=float(values.get(prefix + "TIMEOUT", "60")),
                max_tokens=int(values.get(prefix + "MAX_TOKENS", "512")),
                token_limit_field=values.get(prefix + "TOKEN_LIMIT_FIELD", "max_tokens"),
                temperature=None if not temperature else float(temperature),
            )
        except ProviderError:
            raise
        except (ValueError, TypeError):
            raise ProviderError("provider numeric options are invalid") from None


def load_provider_catalog(path: str | Path = ".env") -> ProviderCatalog:
    """Read literal KEY=value entries; quotes/comments/export accepted, no expansion.

    Process environment variables never override the file. Selected providers are
    validated lazily so an unfinished secondary entry does not block the primary.
    """
    try:
        with Path(path).open(encoding="utf-8") as stream:
            text = stream.read(65537)
    except (OSError, UnicodeError):
        raise ProviderError("cannot read provider .env file") from None
    if len(text) > 65536:
        raise ProviderError("provider .env file exceeds 64 KiB")
    values = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or key in values:
            raise ProviderError(f"invalid or duplicate .env entry at line {lineno}")
        try:
            parts = shlex.split(value, comments=True, posix=True)
        except ValueError:
            raise ProviderError(f"invalid .env quoting at line {lineno}") from None
        if len(parts) > 1:
            raise ProviderError(f"quote .env values containing spaces at line {lineno}")
        values[key] = parts[0] if parts else ""
    names = tuple(name.strip() for name in values.get("PROVIDERS", "").split(","))
    if (not names or any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in names)
            or len(set(names)) != len(names)):
        raise ProviderError("PROVIDERS must list unique lowercase provider names separated by commas")
    default = values.get("DEFAULT_PROVIDER", names[0])
    if default not in names:
        raise ProviderError("DEFAULT_PROVIDER must be listed in PROVIDERS")
    return ProviderCatalog(names, default, values)
