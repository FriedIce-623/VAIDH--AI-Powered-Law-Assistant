"""Timeout and retry tests for the Gemini gateway. The real google-genai client talks to a local
server on 127.0.0.1 that can hang, drop the connection or fail, so these exercise the actual HTTP
timeout. Nothing is sent to Google and the key is a dummy."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config, llm_gateway as gw

pytest.importorskip("google.genai")

REPLY = json.dumps({
    "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
}).encode()


@pytest.fixture
def server(monkeypatch):
    """`behaviours` is what each request gets, in order; the last one repeats."""
    state = SimpleNamespace(behaviours=["ok"], requests=[], sleeps=[], release=threading.Event())

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            step = state.behaviours[min(len(state.requests), len(state.behaviours) - 1)]
            state.requests.append((self.path, body, self.headers.get("X-Server-Timeout")))
            if step == "hang":
                state.release.wait(20)
            if step in ("hang", "drop"):
                self.close_connection = True
                return
            data = REPLY if step == "ok" else b'{"error": {"code": 504, "message": "deadline", "status": "DEADLINE_EXCEEDED"}}'
            self.send_response(200 if step == "ok" else 504)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{http.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gw, "MIN_CALL_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(gw, "time", SimpleNamespace(monotonic=time.monotonic, sleep=state.sleeps.append))
    yield state
    state.release.set()
    http.shutdown()
    http.server_close()


def test_default_limit_is_60_seconds_and_success_sends_one_request(server):
    llm = gw.LLMGateway()
    assert llm.generate("system", "prompt").text == "hello"
    assert [r[2] for r in server.requests] == ["60"], "one request, carrying the limit"
    assert (llm.usage.model_calls, llm.usage.failed_model_calls) == (1, 0) and server.sleeps == []


@pytest.mark.parametrize("failure", ["hang", "drop", "504"])
def test_lost_reply_is_retried_once_and_then_succeeds(server, monkeypatch, failure):
    monkeypatch.setattr(gw, "REQUEST_TIMEOUT_SECONDS", 0.5)
    server.behaviours = [failure, "ok"]
    llm = gw.LLMGateway()
    assert llm.generate("system", "prompt").text == "hello"
    assert len(server.requests) == 2, "exactly one repeat, and none after success"
    assert server.requests[0][:2] == server.requests[1][:2], "the retry is the same request"
    assert [c["ok"] for c in llm.usage.calls_log] == [False, True]
    assert (llm.usage.input_tokens, llm.usage.output_tokens) == (7, 3)
    assert server.sleeps == [2], "waits before retrying"


def test_a_server_that_never_replies_fails_after_the_retry_limit(server, monkeypatch):
    monkeypatch.setattr(gw, "REQUEST_TIMEOUT_SECONDS", 0.3)
    server.behaviours = ["hang"]
    llm = gw.LLMGateway()
    start = time.monotonic()
    with pytest.raises(RuntimeError, match=r"failed after 5 attempts: .*timed out"):
        llm.generate("system", "prompt")
    assert time.monotonic() - start < 10
    assert len(server.requests) == 5, "the library must not add retries of its own"
    assert (llm.usage.model_calls, llm.usage.failed_model_calls) == (5, 5)
    assert server.sleeps == [2, 4, 8, 16]
