"""Local, opt-in API capture for unmodified harness clients.

Never executes tools, infers execution from a model response, or records HTTP
headers. The upstream destination is fixed at startup; redirects are not followed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import re
import sys
import subprocess
import threading
import secrets as secret_generator
from urllib.parse import urlsplit
from uuid import uuid4

ROUTES = {"openai-chat": "/v1/chat/completions",
          "openai-responses": "/v1/responses", "anthropic": "/v1/messages"}
LIMIT = 8 * 1024 * 1024
ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
SENSITIVE = {"authorization", "apikey", "xapikey", "accesstoken", "refreshtoken",
             "password", "secret", "clientsecret", "cookie", "setcookie", "privatekey",
             "token", "credentials"}
REDACTED = "[REDACTED]"


def now():
    return datetime.now(timezone.utc).isoformat()


def strict_json(data):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("duplicate key")
            out[k] = v
        return out
    def invalid(_):
        raise ValueError("non-finite value")
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


@dataclass(frozen=True)
class ProxyConfig:
    upstream: str
    protocol: str
    client_key: str = field(repr=False)
    upstream_key: str = field(default="", repr=False)
    timeout: float = 60
    limit: int = LIMIT

    def __post_init__(self):
        try:
            p = urlsplit(self.upstream)
            _ = p.port
        except ValueError:
            raise ValueError("invalid upstream endpoint") from None
        if (self.protocol not in ROUTES or p.scheme not in ("https", "http") or
                not p.hostname or p.username is not None or p.password is not None or
                p.query or p.fragment or not p.path or
                any(c.isspace() or ord(c) < 32 for c in self.upstream) or
                (p.scheme == "http" and p.hostname not in ("127.0.0.1", "::1", "localhost"))):
            raise ValueError("upstream must be a fixed HTTPS endpoint or loopback HTTP endpoint")
        if (len(self.client_key) < 32 or
                any(not 32 <= ord(c) <= 126 for key in self.secrets for c in key)):
            raise ValueError("local keys must be at least 32 printable characters")
        if len(set(self.secrets)) != len(self.secrets):
            raise ValueError("client and upstream credentials must be distinct")
        if not 0 < self.limit <= LIMIT or not 0 < self.timeout <= 600:
            raise ValueError("capture limit or timeout outside permitted range")

    @property
    def secrets(self):
        return tuple(k for k in (self.client_key, self.upstream_key) if k)


def sanitize(value, secrets):
    if isinstance(value, str):
        for secret in sorted(secrets, key=len, reverse=True):
            value = value.replace(secret, REDACTED)
        return value
    if isinstance(value, list):
        return [sanitize(v, secrets) for v in value]
    if isinstance(value, dict):
        return {sanitize(k, secrets): REDACTED if re.sub(r"[^a-z]", "", k.lower()) in SENSITIVE
                else sanitize(v, secrets) for k, v in value.items()}
    return value


def capture_body(data, secrets, *, sse=False, omitted=False):
    if omitted:
        return {"omitted": "capture size limit exceeded"}
    try:
        if sse:
            # Store decoded payloads, not raw headers or unparseable stream text.
            # Join data lines in each event according to SSE framing.
            raw = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            frames = []
            for event in raw.split("\n\n"):
                lines = [l[5:].removeprefix(" ") for l in event.split("\n") if l.startswith("data:")]
                if lines:
                    value = "\n".join(lines)
                    frames.append("[DONE]" if value == "[DONE]" else strict_json(value))
            if not frames:
                return {"omitted": "no parseable SSE data"}
            # A credential may span text/argument deltas. Suppress the capture
            # if concatenated delta strings contain a configured key.
            fragments = []
            def collect(v):
                if isinstance(v, dict):
                    for k, x in v.items():
                        if k in ("text", "content", "arguments", "partial_json", "delta", "thinking") and isinstance(x, str):
                            fragments.append(x)
                        else:
                            collect(x)
                elif isinstance(v, list):
                    for x in v:
                        collect(x)
            collect(frames)
            if any(s in "".join(fragments) for s in secrets):
                return {"omitted": "configured credential in streamed content"}
            return {"sse_events": sanitize(frames, secrets)}
        return {"json": sanitize(strict_json(data), secrets)}
    except (ValueError, UnicodeError, RecursionError):
        return {"omitted": "body is not supported JSON/SSE"}


class CaptureStore:
    def __init__(self, output):
        self.path = Path(output)
        self.path.mkdir(mode=0o700, parents=False, exist_ok=False)

    def save(self, record):
        raw = json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
        envelope = {"record": record, "record_sha256": sha256(raw).hexdigest()}
        # Private files from creation; unique IDs; publish atomically only after flush.
        tmp = self.path / (record["event_id"] + ".tmp")
        dst = self.path / (record["event_id"] + ".json")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(envelope, f, ensure_ascii=False, allow_nan=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            tmp.rename(dst)
        finally:
            tmp.unlink(missing_ok=True)


def make_handler(cfg, store, *, run_session=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(cfg.timeout)

        def log_message(self, *_):
            pass  # Request paths and headers are never written to logs.

        def error_json(self, code, message):
            data = json.dumps({"error": message}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(data)

        def authenticated(self, key):
            bearer = self.headers.get_all("Authorization", [])
            api = self.headers.get_all("x-api-key", [])
            if len(bearer) + len(api) != 1 or not key:
                return False
            provided = bearer[0].removeprefix("Bearer ") if bearer else api[0]
            if bearer and not bearer[0].startswith("Bearer "):
                return False
            return hmac.compare_digest(provided.encode(), key.encode())

        def do_POST(self):
            if self.path != ROUTES[cfg.protocol]:
                self.error_json(404, "unsupported route")
                return
            if not self.authenticated(cfg.client_key):
                self.error_json(401, "authentication required")
                return
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isdigit():
                self.error_json(411, "a single Content-Length is required")
                return
            size = int(lengths[0])
            if size > cfg.limit:
                self.error_json(413, "request exceeds configured size limit")
                return
            data = self.rfile.read(size)
            try:
                body = strict_json(data)
                if len(data) != size or not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeError, RecursionError):
                self.error_json(400, "valid JSON object required")
                return
            self.forward(data)

        def forward(self, data):
            p = urlsplit(cfg.upstream)
            connection = (HTTPSConnection if p.scheme == "https" else HTTPConnection)(
                p.hostname, p.port, timeout=cfg.timeout)
            exchange = uuid4().hex
            session = self.headers.get("X-Forge-Session", "")
            session = run_session or (session if ID.fullmatch(session) else exchange)
            # The session is explicit operator metadata, not a retained header dump.
            record = {"format_version": 1, "event_id": exchange, "session_id": sanitize(session, cfg.secrets),
                      "timestamp": now(), "kind": "model_api_exchange", "protocol": cfg.protocol,
                      "request": capture_body(data, cfg.secrets), "status": None,
                      "complete": False, "tool_calls_are_requests": True,
                      "execution_independently_verified": False}
            headers = {"Content-Type": "application/json", "Accept": "*/*", "Accept-Encoding": "identity"}
            if cfg.protocol == "anthropic":
                headers["anthropic-version"] = self.headers.get("anthropic-version", "2023-06-01")
                if self.headers.get("anthropic-beta"):
                    headers["anthropic-beta"] = self.headers["anthropic-beta"]
                if cfg.upstream_key:
                    headers["x-api-key"] = cfg.upstream_key
            elif cfg.upstream_key:
                headers["Authorization"] = "Bearer " + cfg.upstream_key
            captured = bytearray()
            truncated = False
            response_started = False
            sse = False
            try:
                connection.request("POST", p.path, body=data, headers=headers)
                response = connection.getresponse()
                record["status"] = response.status
                media = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
                sse = media == "text/event-stream"
                if 300 <= response.status < 400 or response.getheader("Content-Encoding", "identity") != "identity":
                    raise ValueError("unsupported upstream response")
                self.send_response(response.status)
                self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
                self.send_header("X-Forge-Exchange-ID", exchange)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                response_started = True
                while True:
                    chunk = response.read1(16384)
                    if not chunk:
                        break
                    if not truncated and len(captured) + len(chunk) <= cfg.limit:
                        captured.extend(chunk)
                    else:
                        truncated = True
                        captured.clear()
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                # HTTPResponse.read1 can return EOF on a truncated fixed-length body.
                if response.length not in (None, 0):
                    raise OSError("incomplete upstream response")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                record["complete"] = True
            except Exception:
                # No exception messages or provider headers are retained.
                record["failure"] = "transport_or_stream_failure"
                self.close_connection = True
                if not response_started:
                    try:
                        self.error_json(502, "upstream request failed")
                    except OSError:
                        pass
            finally:
                connection.close()
                record["response"] = capture_body(bytes(captured), cfg.secrets, sse=sse, omitted=truncated)
                record["finished_at"] = now()
                try:
                    store.save(record)
                except (OSError, ValueError, RecursionError):
                    print("capture evidence write failed for exchange " + exchange, file=sys.stderr, flush=True)

    return Handler


def serve_capture(upstream, protocol, output, port=8788):
    cfg = ProxyConfig(upstream, protocol, os.environ.get("FORGE_CAPTURE_CLIENT_KEY", ""),
                      os.environ.get("FORGE_CAPTURE_UPSTREAM_KEY", ""))
    store = CaptureStore(output)
    with ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg, store)) as server:
        print(f"Capture proxy listening on 127.0.0.1:{server.server_port}; policies: local-only, no header logging.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def launch_capture(upstream, protocol, output, command, port=8788):
    """Run a user-selected harness in the foreground with a local API endpoint.

    No source changes, tool hooks, shell interpretation or prompt modification.
    Only clients that honor the selected standard base URL environment variables
    are covered. Visible tool calls/results are protocol observations, not proof
    of local execution. The caller must own/authorize the harness and endpoint.
    """
    if not command:
        raise ValueError("a harness command is required following --")
    upstream_key = os.environ.get("FORGE_CAPTURE_UPSTREAM_KEY", "")
    local_key = secret_generator.token_hex(32)
    cfg = ProxyConfig(upstream, protocol, local_key, upstream_key)
    store = CaptureStore(output)
    session = uuid4().hex
    with ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg, store, run_session=session)) as server:
        origin = f"http://127.0.0.1:{server.server_port}"
        env = os.environ.copy()
        # Prevent passing the configured upstream credential to the child.
        # Remove other environment entries equal to that key as well.
        env.pop("FORGE_CAPTURE_UPSTREAM_KEY", None)
        if upstream_key:
            env = {k: v for k, v in env.items() if v != upstream_key}
        env.pop("FORGE_CAPTURE_CLIENT_KEY", None)
        if protocol == "anthropic":
            env.pop("ANTHROPIC_AUTH_TOKEN", None)
            env["ANTHROPIC_BASE_URL"] = origin
            env["ANTHROPIC_API_KEY"] = local_key
        else:
            env["OPENAI_BASE_URL"] = origin + "/v1"
            env["OPENAI_API_KEY"] = local_key
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"Forge capture session {session}; launching harness in foreground.", flush=True)
        record = {"format_version": 1, "kind": "harness_process", "event_id": uuid4().hex,
                  "session_id": session, "timestamp": now(), "protocol": protocol,
                  "executable": sanitize(Path(command[0]).name, cfg.secrets),
                  "exit_code": None, "failure": None}
        result = 1
        try:
            child = subprocess.Popen(command, env=env)
            record["pid"] = child.pid
            try:
                result = child.wait()
            except KeyboardInterrupt:
                # In a foreground terminal SIGINT normally goes to both parent
                # and child. Wait for exit; do not silently orphan the child.
                try:
                    result = child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        result = child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        result = child.wait()
            record["exit_code"] = result
        except OSError:
            record["failure"] = "harness_launch_failed"
        finally:
            server.shutdown()
            thread.join()
            record["finished_at"] = now()
            store.save(record)
        return result if result >= 0 else 128 - result
