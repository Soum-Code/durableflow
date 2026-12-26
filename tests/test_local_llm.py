from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from durableflow import ModelRequest, ModelResponse, ToolCall
from examples import local_llm
from examples.support_agent import AGENT


def test_adapter_speaks_the_openai_chat_format(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[dict[str, Any]] = []
    call = {"id": "c2", "function": {"name": "escalate", "arguments": '{"order_id": "B"}'}}

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            body = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    asked = ModelResponse(tool_calls=[ToolCall(id="c1", name="lookup_order", arguments={"a": 1})])
    request = ModelRequest(
        config=local_llm.LLM_CONFIG,
        tools=AGENT.specs,
        messages=[
            {"role": "user", "content": {"order_id": "B"}},
            {"role": "assistant", "content": asked.model_dump(mode="json")},
            {"role": "tool", "name": "lookup_order", "content": {"refundable": False}},
        ],
    )
    with HTTPServer(("127.0.0.1", 0), Stub) as server:
        threading.Thread(target=server.handle_request, daemon=True).start()
        monkeypatch.setattr(local_llm, "BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        response = local_llm.local_llm(request)

    assert response.tool_calls == [ToolCall(id="c2", name="escalate", arguments={"order_id": "B"})]
    system, user, assistant, tool = received[0]["messages"]
    assert system["content"] == local_llm.LLM_CONFIG.system_prompt
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "c1"
    assert json.loads(user["content"]) == {"order_id": "B"}
    assert received[0]["temperature"] == 0
    assert len(received[0]["tools"]) == 3
