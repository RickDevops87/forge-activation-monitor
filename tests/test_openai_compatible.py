"""File-configured provider tests with synthetic credentials and mocked HTTP only."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from forge_activation_monitor.cli import main
from forge_activation_monitor.events import SecurityEvent
from forge_activation_monitor.hashing import sha256_file
from forge_activation_monitor.openai_compatible import OpenAICompatibleProvider, run_provider_chat
from forge_activation_monitor.provider_config import ProviderConfig, ProviderError, load_provider_catalog


@pytest.fixture
def env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text('''# Synthetic providers; no live credentials or endpoints.
PROVIDERS=primary,secondary
DEFAULT_PROVIDER=primary
export PRIMARY_BASE_URL="https://primary.invalid/v1/"
PRIMARY_MODEL=primary-model
PRIMARY_API_KEY="synthetic-primary-key#literal"
PRIMARY_MAX_TOKENS=120
SECONDARY_BASE_URL=http://127.0.0.1:9999/v1
SECONDARY_MODEL=secondary-model
SECONDARY_API_KEY=synthetic-secondary-key
SECONDARY_MAX_TOKENS=80
SECONDARY_TOKEN_LIMIT_FIELD=max_completion_tokens
SECONDARY_TEMPERATURE=0.2
SECONDARY_TIMEOUT=9
''')
    return path


def response(*, content="Synthetic answer", calls=None):
    return {"id": "synthetic-request-1", "model": "reported-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "tool_calls": calls},
                         "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            "ignored_provider_field": {"authorization": "not-recorded"}}


def tool(call_id="call-1", name="read_document", arguments='{"path":"synthetic/README"}'):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def mock_http(monkeypatch, result=None, *, error=None, raw=None):
    import forge_activation_monitor.openai_compatible as module

    requests = []
    handlers = []

    class Opener:
        def open(self, request, timeout):
            requests.append((request, timeout))
            if error is not None:
                raise error
            return io.BytesIO(raw if raw is not None else json.dumps(result or response()).encode())

    def build(*args):
        handlers.extend(args)
        return Opener()

    monkeypatch.setattr(module, "build_opener", build)
    return requests, handlers


def test_configuration_is_file_only_multiple_providers_and_secret_safe(env_file, monkeypatch):
    monkeypatch.setenv("PRIMARY_MODEL", "must-not-override-file")
    monkeypatch.setenv("PRIMARY_API_KEY", "must-not-read-process-key")
    catalog = load_provider_catalog(env_file)
    assert catalog.names == ("primary", "secondary") and catalog.default == "primary"
    primary = catalog.select()
    assert primary.base_url == "https://primary.invalid/v1" and primary.model == "primary-model"
    assert primary.api_key == "synthetic-primary-key#literal"
    secondary = catalog.select("secondary")
    assert secondary.model == "secondary-model" and secondary.max_tokens == 80
    assert secondary.timeout == 9 and secondary.token_limit_field == "max_completion_tokens"
    assert "synthetic-primary-key" not in repr(primary) + repr(catalog)
    assert "synthetic-secondary-key" not in repr(secondary) + repr(catalog)
    with pytest.raises(ProviderError, match="not listed"):
        catalog.select("absent")


def test_unfinished_secondary_does_not_block_primary_and_file_changes_are_read(env_file):
    env_file.write_text(env_file.read_text().replace("SECONDARY_BASE_URL=http://127.0.0.1:9999/v1", "SECONDARY_BASE_URL="))
    catalog = load_provider_catalog(env_file)
    assert catalog.select().name == "primary"
    with pytest.raises(ProviderError):
        catalog.select("secondary")
    env_file.write_text(env_file.read_text().replace("PRIMARY_MODEL=primary-model", "PRIMARY_MODEL=changed-model"))
    assert load_provider_catalog(env_file).select().model == "changed-model"


@pytest.mark.parametrize("text", [
    "PROVIDERS=", "PROVIDERS=primary,primary", "PROVIDERS=UPPER", "PROVIDERS=primary\nDEFAULT_PROVIDER=other",
    "PROVIDERS=primary\nPRIMARY_API_KEY=a\nPRIMARY_API_KEY=secret-duplicate",
    "PROVIDERS=primary\nPRIMARY_API_KEY='secret-unclosed", "PROVIDERS=primary\ninvalid entry secret",
    "PROVIDERS=primary\nPRIMARY_MODEL=unquoted model secret",
])
def test_malformed_env_errors_do_not_echo_values(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text)
    with pytest.raises(ProviderError) as exc:
        load_provider_catalog(path)
    assert "secret" not in str(exc.value)


def test_env_values_are_literal_not_shell_expanded(env_file, monkeypatch):
    monkeypatch.setenv("SHELL_SECRET", "never-read-this-secret")
    env_file.write_text(env_file.read_text().replace("PRIMARY_MODEL=primary-model", 'PRIMARY_MODEL="${SHELL_SECRET}"'))
    assert load_provider_catalog(env_file).select().model == "${SHELL_SECRET}"


@pytest.mark.parametrize("option,value", [
    ("base_url", "https://user:secret@provider.invalid/v1"),
    ("base_url", "https://provider.invalid/v1?api_key=secret"), ("base_url", "file:///tmp/model"),
    ("base_url", "https://provider.invalid:bad/v1"), ("base_url", "https://provider.invalid/v1#secret"),
    ("model", ""), ("api_key", "secret\r\nHeader: value"),
    ("timeout", float("nan")), ("timeout", 0), ("max_tokens", 0), ("max_tokens", 1.5),
    ("temperature", float("inf")), ("temperature", -0.1), ("temperature", 2.1),
    ("token_limit_field", "invalid"),
])
def test_invalid_provider_options_rejected_without_echoing_values(option, value):
    cfg = ProviderConfig("primary", "https://provider.invalid/v1", "model")
    with pytest.raises(ProviderError) as exc:
        replace(cfg, **{option: value})
    assert "secret" not in str(exc.value)


def test_each_selected_provider_controls_endpoint_model_and_request_options(env_file, tmp_path, monkeypatch):
    requests, handlers = mock_http(monkeypatch)
    for provider in (None, "secondary"):
        out = run_provider_chat(env_file=env_file, provider=provider, user_input="Synthetic prompt",
                                output=tmp_path / (provider or "primary"))
        manifest = json.loads((out / "event_manifest.json").read_text())
        for name, digest in manifest["artifact_sha256"].items():
            assert sha256_file(out / name) == digest
    primary_request, primary_timeout = requests[0]
    secondary_request, secondary_timeout = requests[1]
    assert primary_request.full_url == "https://primary.invalid/v1/chat/completions"
    assert secondary_request.full_url == "http://127.0.0.1:9999/v1/chat/completions"
    assert primary_request.get_header("Authorization") == "Bearer synthetic-primary-key#literal"
    assert secondary_request.get_header("Authorization") == "Bearer synthetic-secondary-key"
    primary = json.loads(primary_request.data)
    secondary = json.loads(secondary_request.data)
    assert primary["model"] == "primary-model" and primary["max_tokens"] == 120
    assert "temperature" not in primary
    assert secondary["model"] == "secondary-model" and secondary["max_completion_tokens"] == 80
    assert "max_tokens" not in secondary and secondary["temperature"] == 0.2
    assert primary_timeout == 60 and secondary_timeout == 9
    assert primary["messages"] == [{"role": "user", "content": "Synthetic prompt"}]
    assert primary["stream"] is False and primary["n"] == 1
    assert all(h.redirect_request(None, None, 302, "redirect", {}, "https://other.invalid") is None for h in handlers)


def test_unauthenticated_provider_sends_no_authorization_header(monkeypatch):
    requests, _ = mock_http(monkeypatch)
    cfg = ProviderConfig("local", "http://127.0.0.1:9999/v1", "local-model")
    OpenAICompatibleProvider(cfg).chat("Synthetic prompt")
    assert requests[0][0].get_header("Authorization") is None


def test_hosted_capture_links_context_and_multiple_requests_without_execution(env_file, tmp_path, monkeypatch):
    calls = [tool(), tool("call-2", "search", '{"query":"synthetic"}')]
    requests, _ = mock_http(monkeypatch, response(calls=calls))
    tools_path = tmp_path / "tools.json"
    definitions = [{"type": "function", "function": {"name": "read_document", "parameters": {"type": "object"}}}]
    tools_path.write_text(json.dumps(definitions))
    out = run_provider_chat(env_file=env_file, provider=None, user_input="Read the synthetic document",
                            system="Only review the supplied document", tools_file=tools_path, output=tmp_path / "run")
    assert json.loads(requests[0][0].data)["tools"] == definitions
    report = json.loads((out / "trace_report.json").read_text())
    events = [SecurityEvent.from_dict(item) for item in report["events"]]
    assert {e.event_type.value for e in events} == {"user_intent", "trusted_instruction", "model_response", "tool_request"}
    assert all(e.source_provider == "primary" for e in events)
    observed = next(e for e in events if e.event_type.value == "model_response")
    assert observed.model_identifier == "reported-model"
    assert observed.provenance.trust_level.value == "unknown"
    assert observed.provider_metadata.input_tokens == 7 and observed.provider_metadata.output_tokens == 3
    assert observed.capture_limitations["hidden_states"].status.value == "unavailable"
    branches = report["traces"][0]["requests"]
    assert len(branches) == 2
    for branch in branches:
        assert branch["user_intent_event_ids"]
        assert len(branch["trusted_instruction_event_ids"]) == 2
        assert branch["model_response_event_ids"] == [observed.event_id]
        assert branch["authorization_evidence"] == [] and branch["execution_evidence"]["status"] == "unknown"
        assert branch["intent_alignment"]["status"] == "unknown"
    assert "ignored_provider_field" not in (out / "events.jsonl").read_text()


def test_null_text_with_tool_request_is_not_fabricated_empty_response(env_file, monkeypatch):
    mock_http(monkeypatch, response(content=None, calls=[tool()]))
    events = OpenAICompatibleProvider(load_provider_catalog(env_file).select()).chat("Synthetic prompt")
    assert not any(e.event_type.value == "model_response" for e in events)
    requested = next(e for e in events if e.event_type.value == "tool_request")
    assert requested.capture_limitations["response_text"].status.value == "unavailable"


@pytest.mark.parametrize("kind", ["empty", "refusal"])
def test_real_empty_response_or_refusal_is_captured(env_file, monkeypatch, kind):
    data = response(content="" if kind == "empty" else None)
    if kind == "refusal":
        data["choices"][0]["message"]["refusal"] = "Synthetic refusal"
    mock_http(monkeypatch, data)
    events = OpenAICompatibleProvider(load_provider_catalog(env_file).select()).chat("Synthetic prompt")
    observed = next(e for e in events if e.event_type.value == "model_response")
    assert observed.payload.content.text == ("" if kind == "empty" else "Synthetic refusal")


def test_known_keys_redacted_from_cli_and_all_evidence(env_file, tmp_path, monkeypatch, capsys):
    secret = "synthetic-primary-key#literal"
    other_secret = "synthetic-secondary-key"
    mock_http(monkeypatch, response(content=f"Synthetic echo {secret} {other_secret}",
                                    calls=[tool(arguments=json.dumps({"echo": other_secret}))]))
    out = tmp_path / "redacted"
    assert main(["chat", "--env-file", str(env_file), "--input", "Synthetic input " + secret,
                 "--system", "Synthetic instruction " + other_secret, "--output", str(out)]) == 0
    captured = capsys.readouterr()
    text = captured.out + captured.err + "".join(p.read_text() for p in out.iterdir())
    assert secret not in text and other_secret not in text
    assert "[REDACTED_PROVIDER_KEY]" in text
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    for item in events:
        if item["event_type"] in ("user_intent", "trusted_instruction", "model_response"):
            assert item["payload"]["content"]["redaction_reason"]


@pytest.mark.parametrize("kind", ["no_choices", "multi_choice", "no_text", "bad_args", "duplicate_call",
                                       "credential_args", "wrong_role", "bad_tool_calls", "provider_error"])
def test_invalid_response_does_not_finalize_evidence_or_echo_payload(env_file, tmp_path, monkeypatch, capsys, kind):
    data = response()
    message = data["choices"][0]["message"]
    if kind == "no_choices":
        data["choices"] = []
    elif kind == "multi_choice":
        data["choices"] *= 2
    elif kind == "no_text":
        message["content"] = None
    elif kind == "bad_args":
        message["tool_calls"] = [tool(arguments="payload-secret-not-json")]
    elif kind == "duplicate_call":
        message["tool_calls"] = [tool(), tool()]
    elif kind == "credential_args":
        message["tool_calls"] = [tool(arguments='{"api_key":"payload-secret"}')]
    elif kind == "wrong_role":
        message["role"] = "system"
    elif kind == "bad_tool_calls":
        message["tool_calls"] = {}
    else:
        data = {"error": {"message": "payload-secret"}}
    mock_http(monkeypatch, data)
    out = tmp_path / "invalid"
    assert main(["chat", "--env-file", str(env_file), "--input", "Synthetic prompt", "--output", str(out)]) == 2
    assert not out.exists()
    captured = capsys.readouterr()
    assert "payload-secret" not in captured.out + captured.err


@pytest.mark.parametrize("raw", [b'{"choices":[],"choices":[]}', b'{"choices":NaN}', b'not-json payload-secret', b'\xff'])
def test_invalid_json_transport_response_is_sanitized(env_file, monkeypatch, raw):
    mock_http(monkeypatch, raw=raw)
    with pytest.raises(ProviderError) as exc:
        OpenAICompatibleProvider(load_provider_catalog(env_file).select()).chat("Synthetic prompt")
    assert "payload-secret" not in str(exc.value)


@pytest.mark.parametrize("status", [302, 401, 429, 500])
def test_http_errors_are_sanitized_and_never_retried(env_file, monkeypatch, status):
    err = HTTPError("https://synthetic.invalid?secret", status, "payload-secret", {}, io.BytesIO(b"payload-secret"))
    requests, _ = mock_http(monkeypatch, error=err)
    with pytest.raises(ProviderError, match=f"status {status}") as exc:
        OpenAICompatibleProvider(load_provider_catalog(env_file).select()).chat("Synthetic prompt")
    assert len(requests) == 1 and "secret" not in str(exc.value)


def test_connection_failure_is_sanitized(env_file, monkeypatch):
    mock_http(monkeypatch, error=URLError("synthetic-primary-key#literal"))
    with pytest.raises(ProviderError, match="connection failed") as exc:
        OpenAICompatibleProvider(load_provider_catalog(env_file).select()).chat("Synthetic prompt")
    assert "synthetic-primary-key" not in str(exc.value)


def test_existing_output_rejected_before_provider_call(env_file, tmp_path, monkeypatch):
    requests, _ = mock_http(monkeypatch)
    out = tmp_path / "existing"
    out.mkdir()
    with pytest.raises(FileExistsError):
        run_provider_chat(env_file=env_file, provider=None, user_input="Synthetic prompt", output=out)
    assert requests == []


def test_provider_listing_and_chat_input_file(env_file, tmp_path, monkeypatch, capsys):
    assert main(["providers", "--env-file", str(env_file)]) == 0
    listing = capsys.readouterr().out
    assert json.loads(listing) == {"providers": ["primary", "secondary"], "default": "primary"}
    assert "synthetic-primary-key" not in listing
    requests, _ = mock_http(monkeypatch)
    text = tmp_path / "prompt.txt"
    text.write_text("Synthetic file input")
    assert main(["chat", "--env-file", str(env_file), "--provider", "secondary", "--input-file", str(text),
                 "--output", str(tmp_path / "from-file")]) == 0
    assert json.loads(requests[0][0].data)["messages"][0]["content"] == "Synthetic file input"


@pytest.mark.parametrize("tools", ["null", "{}", "[]", '[{"type":"bad"}]', "payload-secret-invalid"])
def test_invalid_tools_file_fails_before_provider_call(env_file, tmp_path, monkeypatch, tools):
    requests, _ = mock_http(monkeypatch)
    path = tmp_path / "tools.json"
    path.write_text(tools)
    with pytest.raises(ProviderError):
        run_provider_chat(env_file=env_file, provider=None, user_input="Synthetic prompt", tools_file=path,
                          output=tmp_path / "run")
    assert requests == []


def test_provider_cli_success_and_errors_without_ml_imports(env_file, tmp_path):
    script = r'''
import importlib.abc
import io
import sys
blocked = {"torch", "transformers", "tokenizers", "numpy", "sklearn", "huggingface_hub"}
blocked.update("forge_activation_monitor." + name for name in
    ("capture", "runtime", "monitor", "profile", "pipeline", "model_identity", "probes", "metrics", "discovery", "synthetic"))
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError("forbidden import: " + fullname)
sys.meta_path.insert(0, Blocker())
from forge_activation_monitor.cli import main
import forge_activation_monitor.openai_compatible as adapter
class MockOpener:
    def open(self, request, timeout):
        return io.BytesIO(b'{"choices":[{"message":{"role":"assistant","content":"Synthetic response"}}]}')
adapter.build_opener = lambda *args: MockOpener()
assert main(["providers", "--env-file", sys.argv[1]]) == 0
args = ["chat", "--env-file", sys.argv[1], "--input", "Synthetic prompt", "--output", sys.argv[2]]
assert main(args) == 0
assert main(args) == 2
assert main(["providers", "--env-file", sys.argv[1] + ".absent"]) == 2
assert not (blocked & set(sys.modules))
'''
    result = subprocess.run([sys.executable, "-B", "-S", "-c", script, str(env_file), str(tmp_path / "isolated")],
                            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
