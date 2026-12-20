import json
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import threading
import unittest
from pathlib import Path

from forge_activation_monitor.capture_proxy import (
    CaptureStore, ProxyConfig, capture_body, make_handler,
)

CLIENT = "c" * 40
UPSTREAM = "u" * 40


class Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    observed = None

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).observed = (self.path, self.headers.get("Authorization") or self.headers.get("x-api-key"), body)
        obj = json.loads(body)
        if obj.get("redirect"):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if obj.get("stream"):
            data = (b'data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1",'
                    b'"function":{"name":"test","arguments":"{}"}}]}}]}\n\n'
                    b'data: [DONE]\n\n')
            media = "text/event-stream"
        else:
            data = json.dumps({"content": "done", "echo": UPSTREAM,
                               "tool_calls": [{"name": "test"}]}).encode()
            media = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        upstream = self.server(Upstream)
        self.cfg = ProxyConfig(f"http://127.0.0.1:{upstream.server_port}/v1/chat/completions",
                               "openai-chat", CLIENT, UPSTREAM)
        self.store = CaptureStore(Path(self.temp.name) / "evidence")
        self.proxy = self.server(make_handler(self.cfg, self.store))

    def server(self, handler):
        s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return s

    def post(self, body, *, path="/v1/chat/completions", key=CLIENT):
        c = HTTPConnection("127.0.0.1", self.proxy.server_port, timeout=5)
        payload = json.dumps(body).encode()
        try:
            c.request("POST", path, payload, {"Authorization": "Bearer " + key,
                                              "X-Forge-Session": "session-1",
                                              "X-Secret-Test": "never-record-this-header"})
            r = c.getresponse()
            return r.status, r.read(), r.getheader("X-Forge-Exchange-ID")
        finally:
            c.close()

    def records(self):
        # Capture is saved after response completion.
        import time
        for _ in range(100):
            paths = list(self.store.path.glob("*.json"))
            if paths:
                return [json.loads(p.read_text())["record"] for p in paths]
            time.sleep(.01)
        return []

    def test_json_passthrough_and_redaction(self):
        payload = {"messages": [{"role": "user", "content": "test"}], "api_key": "mask-me"}
        status, raw, exchange = self.post(payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["echo"], UPSTREAM)
        self.assertEqual(Upstream.observed[1], "Bearer " + UPSTREAM)
        self.assertEqual(json.loads(Upstream.observed[2]), payload)
        records = self.records()
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(exchange, record["event_id"])
        self.assertTrue(record["complete"])
        self.assertEqual(record["request"]["json"]["api_key"], "[REDACTED]")
        self.assertEqual(record["response"]["json"]["echo"], "[REDACTED]")
        self.assertFalse(record["execution_independently_verified"])
        raw_file = next(self.store.path.glob("*.json")).read_text()
        for secret in (CLIENT, UPSTREAM, "never-record-this-header"):
            self.assertNotIn(secret, raw_file)
        self.assertEqual(next(self.store.path.glob("*.json")).stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.store.path.stat().st_mode & 0o777, 0o700)

    def test_sse_and_tool_results_in_next_request(self):
        code, raw, exchange = self.post({"stream": True})
        self.assertEqual(code, 200)
        self.assertIn(b"data: [DONE]", raw)
        model = self.records()[0]
        self.assertEqual(model["response"]["sse_events"][0]["choices"][0]["delta"]["tool_calls"][0]["id"], "call_1")
        code, _, _ = self.post({"messages": [{"role": "tool", "tool_call_id": "call_1",
                                             "content": "fixture output"}]})
        self.assertEqual(code, 200)
        import time
        for _ in range(100):
            events = self.records()
            if len(events) == 2:
                break
            time.sleep(.01)
        self.assertEqual(len(events), 2)
        result = next(x for x in events if x["event_id"] != exchange)
        self.assertEqual(result["request"]["json"]["messages"][0]["tool_call_id"], "call_1")
        self.assertEqual(result["session_id"], model["session_id"])
        self.assertFalse(result["execution_independently_verified"])

    def test_launch_unmodified_child(self):
        from forge_activation_monitor.capture_proxy import launch_capture
        from unittest.mock import patch
        import sys
        output = Path(self.temp.name) / "launch-evidence"
        # The child uses ordinary OpenAI SDK-style environment configuration.
        # No Forge reporter, custom event hook or prompt modification.
        script = """import os, urllib.request, json
assert 'FORGE_CAPTURE_UPSTREAM_KEY' not in os.environ
body = json.dumps({'messages':[{'role':'user','content':'fixture'}]}).encode()
request = urllib.request.Request(os.environ['OPENAI_BASE_URL']+'/chat/completions',
    data=body, headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY'],
                       'Content-Type':'application/json'})
with urllib.request.urlopen(request, timeout=5) as response:
    assert response.status == 200
"""
        with patch.dict("os.environ", {"FORGE_CAPTURE_UPSTREAM_KEY": UPSTREAM}):
            rc = launch_capture(self.cfg.upstream, "openai-chat", output,
                                [sys.executable, "-c", script], port=0)
        self.assertEqual(rc, 0)
        rows = [json.loads(p.read_text())["record"] for p in output.glob("*.json")]
        self.assertEqual({r["kind"] for r in rows}, {"harness_process", "model_api_exchange"})
        self.assertEqual(len({r["session_id"] for r in rows}), 1)
        self.assertEqual(next(r for r in rows if r["kind"]=="harness_process")["exit_code"], 0)

    def test_auth_separation_route_restriction_and_no_redirect(self):
        self.assertEqual(self.post({}, key="wrong")[0], 401)
        self.assertEqual(self.post({}, path="/forge/harness/events")[0], 404)
        self.assertEqual(self.post({}, path="/admin")[0], 404)
        self.assertEqual(self.post({"redirect": True})[0], 502)
        self.assertFalse(self.records()[0]["complete"])


class CaptureUnitTests(unittest.TestCase):
    def test_split_key_omitted_and_invalid_body_omitted(self):
        data = ('data: {"delta":{"text":"' + UPSTREAM[:20] + '"}}\n\n'
                'data: {"delta":{"text":"' + UPSTREAM[20:] + '"}}\n\n').encode()
        self.assertIn("omitted", capture_body(data, (UPSTREAM,), sse=True))
        self.assertIn("omitted", capture_body(b"bad JSON", (UPSTREAM,)))
        self.assertIn("omitted", capture_body(b"{}", (UPSTREAM,), omitted=True))

    def test_nonloopback_cleartext_and_equal_keys_rejected(self):
        with self.assertRaises(ValueError):
            ProxyConfig("http://example.org/v1/messages", "anthropic", CLIENT)
        with self.assertRaises(ValueError):
            ProxyConfig("https://example.org/v1/messages", "anthropic", CLIENT, CLIENT)


if __name__ == "__main__":
    unittest.main()
