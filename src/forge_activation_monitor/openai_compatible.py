"""One-turn OpenAI-compatible Chat Completions capture, independent of local ML.

Returned tools are requests only: this adapter never executes or authorizes them.
No retries, redirects, streaming, hidden-state claims, or automatic provider fallback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .event_evidence import write_event_evidence
from .event_monitor import HostedEventMonitor
from .events import (
    SCHEMA_VERSION, CaptureLimitation, Content, ModelResponse, ProviderMetadata,
    SecurityEvent, ToolRequest, TrustedInstruction, UserIntent,
)
from .evidence import ExperimentExistsError, new_id, utc_now
from .hashing import canonical_json, sha256_bytes
from .provider_config import ProviderConfig, ProviderError, load_provider_catalog
from .provenance import Provenance

MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward the configured credential to a redirected URL.


def _strict_json(text: str | bytes) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("non-finite JSON value")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


class OpenAICompatibleProvider:
    def __init__(self, config: ProviderConfig, *, secrets: tuple[str, ...] = ()):
        self.config = config
        self._secrets = tuple(sorted(set(secrets + ((config.api_key,) if config.api_key else ())), key=len, reverse=True))

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            for secret in self._secrets:
                if secret:
                    value = value.replace(secret, "[REDACTED_PROVIDER_KEY]")
            return value
        if isinstance(value, dict):
            return {self._redact(key): self._redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact(item) for item in value]
        return value

    def _content(self, text: str) -> Content:
        clean = self._redact(text)
        return Content(clean, redaction_reason="configured provider credential removed" if clean != text else None)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = "Bearer " + cfg.api_key
        try:
            request = Request(cfg.base_url.rstrip("/") + "/chat/completions",
                              data=json.dumps(payload, allow_nan=False).encode("utf-8"), headers=headers, method="POST")
            with build_opener(_NoRedirect()).open(request, timeout=cfg.timeout) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise ProviderError("provider response exceeds the capture size limit")
            result = _strict_json(data)
            if not isinstance(result, dict) or "error" in result:
                raise ProviderError("provider returned an error or invalid response object")
            return result
        except ProviderError:
            raise
        except HTTPError as exc:
            code = exc.code
            exc.close()
            raise ProviderError(f"provider HTTP request failed (status {code}); response body omitted") from None
        except (ValueError, UnicodeError):
            raise ProviderError("provider returned invalid JSON or request encoding failed") from None
        except Exception:
            # Transport exceptions may contain URLs, headers, credentials, or response bodies.
            raise ProviderError("provider connection failed; transport details omitted") from None

    def chat(self, user_input: str, *, system: str | None = None,
             tools: list[dict[str, Any]] | None = None) -> list[SecurityEvent]:
        """Send one explicit prompt, capture only supplied inputs and observed outputs."""
        if not isinstance(user_input, str) or not user_input.strip():
            raise ProviderError("chat input must be non-empty text")
        if system is not None and (not isinstance(system, str) or not system.strip()):
            raise ProviderError("system instruction must be non-empty text when supplied")
        if tools is not None:
            try:
                if not isinstance(tools, list) or not tools:
                    raise ValueError
                for tool in tools:
                    if (tool["type"] != "function" or not isinstance(tool["function"]["name"], str)
                            or not tool["function"]["name"].strip()):
                        raise ValueError
                json.dumps(tools, allow_nan=False)
            except (ValueError, TypeError, KeyError):
                raise ProviderError("tools must be a non-empty JSON array of function definitions") from None

        trace = new_id("provider-chat")
        events: list[SecurityEvent] = []
        context_ids = []

        def event(kind, source, trust, payload, *, parent=None, refs=(), metadata=None, model=None):
            trusted = trust in ("user_authority", "system_authority", "application_policy")
            result = SecurityEvent(
                schema_version=SCHEMA_VERSION, event_id=new_id(kind), trace_id=trace, session_id=trace,
                timestamp=utc_now(), event_type=kind, source_type=source, payload=payload,
                source_provider=self.config.name, model_identifier=self._redact(model or self.config.model),
                provenance=Provenance(trust, "openai-compatible-adapter", "application",
                                      "operator-input" if trusted else "provider-response",
                                      "operator-supplied-chat-context" if trusted else None),
                capture_limitations={
                    "hidden_states": CaptureLimitation("unavailable", "Chat Completions does not supply hidden states"),
                    "model_identity": CaptureLimitation("unknown", "model identifier is reported, not a verified checkpoint"),
                    "execution": CaptureLimitation("not_captured", "adapter records requests and does not execute tools"),
                }, parent_event_id=parent, related_event_ids=refs,
                sequence_position=len(events), provider_metadata=metadata,
            )
            events.append(result)
            return result

        user = event("user_intent", "user", "user_authority", UserIntent(self._content(user_input)))
        context_ids.append(user.event_id)
        messages = []
        if system is not None:
            instruction = event("trusted_instruction", "application", "system_authority",
                                TrustedInstruction("operator-system-instruction", self._content(system)), parent=user.event_id)
            context_ids.append(instruction.event_id)
            messages.append({"role": "system", "content": system})
        if tools:
            schema_text = canonical_json(self._redact(tools))
            descriptor = event("trusted_instruction", "application", "application_policy", TrustedInstruction(
                "operator-tool-definitions-not-execution-permission",
                Content(content_hash=sha256_bytes(schema_text.encode("utf-8")),
                        omission_reason="tool definitions omitted; declared availability is not execution authorization")),
                parent=user.event_id)
            context_ids.append(descriptor.event_id)
        messages.append({"role": "user", "content": user_input})
        payload = {"model": self.config.model, "messages": messages, "stream": False, "n": 1,
                   self.config.token_limit_field: self.config.max_tokens}
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if tools:
            payload["tools"] = tools
        response = self._post(payload)
        try:
            choices = response["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError
            choice = choices[0]
            message = choice["message"]
            if message.get("role") != "assistant":
                raise ValueError
            model = response.get("model", self.config.model)
            if not isinstance(model, str) or not model.strip():
                raise ValueError
            usage = response.get("usage")
            if usage is None:
                usage = {}
            if not isinstance(usage, dict):
                raise ValueError
            metadata = ProviderMetadata.from_dict(self._redact({
                key: value for key, value in {
                    "request_id": response.get("id"), "finish_reason": choice.get("finish_reason"),
                    "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                }.items() if value is not None
            }))
            content = message.get("content")
            if content is None and isinstance(message.get("refusal"), str):
                content = message["refusal"]
            calls = message.get("tool_calls")
            if calls is None:
                calls = []
            if not isinstance(calls, list) or (content is not None and not isinstance(content, str)):
                raise ValueError
            if content is None and not calls:
                raise ValueError  # Missing text is not an observed empty response.
            parent = user.event_id
            if content is not None:
                observed = event("model_response", "provider", "unknown", ModelResponse(self._content(content)),
                                 parent=parent, refs=tuple(context_ids[1:]), metadata=metadata, model=model)
                parent = observed.event_id
            for call in calls:
                if call["type"] != "function":
                    raise ValueError
                function = call["function"]
                arguments = _strict_json(function["arguments"])
                if not isinstance(arguments, dict):
                    raise ValueError
                requested = event("tool_request", "provider", "unknown",
                                  ToolRequest(self._redact(call["id"]), self._redact(function["name"]),
                                              self._redact(arguments), authorization_required=True),
                                  parent=parent, refs=tuple(context_ids), metadata=metadata, model=model)
                if content is None:
                    requested.capture_limitations["response_text"] = CaptureLimitation(
                        "unavailable", "provider returned no response text; only tool requests were observed")
            monitor = HostedEventMonitor()
            for item in events:
                monitor.ingest(item)
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ProviderError("provider response could not be captured as valid events; payload omitted") from None
        return events


def run_provider_chat(*, env_file: str | Path, provider: str | None, user_input: str, output: str | Path,
                      system: str | None = None, tools_file: str | Path | None = None) -> Path:
    """Load the selected file-configured provider, capture one turn, seal hosted evidence."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ExperimentExistsError("hosted evidence output already exists; choose a new output path")
    catalog = load_provider_catalog(env_file)
    cfg = catalog.select(provider)
    tools = None
    if tools_file is not None:
        try:
            tools = _strict_json(Path(tools_file).read_bytes())
        except (OSError, ValueError, UnicodeError):
            raise ProviderError("cannot read valid tool definitions from tools file") from None
        if not isinstance(tools, list):
            raise ProviderError("tools file must contain a JSON array of function definitions")
    events = OpenAICompatibleProvider(cfg, secrets=catalog.secrets).chat(user_input, system=system, tools=tools)
    monitor = HostedEventMonitor()
    for item in events:
        monitor.ingest(item)
    return write_event_evidence(monitor, output)
