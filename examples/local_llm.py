"""The refund agent on a real LLM served locally (LM Studio, llama.cpp, Ollama).

Runs each ticket live once, then replays it offline: first from the recorded
completions at every step, then with the LLM itself judging three prompts.
Tools never run again; the LLM is reachable because it listens on loopback.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections import deque
from typing import Any

from pydantic import JsonValue

from durableflow import (
    CassetteModel,
    DurableFlowError,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ToolCall,
    compare,
    fork,
    load_events,
    open_store,
    replay,
    resume,
    start,
)
from examples.support_agent import AGENT, CONFIG, TICKETS, WEAKENED_CONFIG, live_tool_calls

BASE_URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:1234/v1")
MODEL_NAME = os.environ.get("LOCAL_LLM_MODEL", "qwen3.5-4b")
PARAMS: dict[str, JsonValue] = {
    "temperature": 0,
    "seed": 7,
    "max_tokens": 1500,
    "reasoning_effort": "none",
}

LLM_CONFIG = ModelConfig(model=MODEL_NAME, system_prompt=CONFIG.system_prompt, params=PARAMS)
LLM_REWORDED_CONFIG = LLM_CONFIG.model_copy(
    update={"system_prompt": CONFIG.system_prompt.replace("; escalate", " and escalate")}
)
LLM_WEAKENED_CONFIG = LLM_CONFIG.model_copy(
    update={"system_prompt": WEAKENED_CONFIG.system_prompt}
)


def _to_openai(messages: list[dict[str, JsonValue]]) -> list[dict[str, Any]]:
    """Translate the example's messages into the OpenAI chat format."""
    converted: list[dict[str, Any]] = []
    pending: deque[str] = deque()
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            reply = ModelResponse.model_validate(content)
            pending.extend(call.id for call in reply.tool_calls)
            calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in reply.tool_calls
            ]
            converted.append({"role": "assistant", "content": reply.text, "tool_calls": calls})
        elif message["role"] == "tool":
            converted.append(
                {"role": "tool", "tool_call_id": pending.popleft(), "content": json.dumps(content)}
            )
        else:
            converted.append({"role": message["role"], "content": json.dumps(content)})
    return converted


def local_llm(request: ModelRequest) -> ModelResponse:
    """A DurableFlow model backed by an OpenAI-compatible chat endpoint."""
    body = {
        **request.config.params,
        "model": request.config.model,
        "messages": [
            {"role": "system", "content": request.config.system_prompt},
            *_to_openai(request.messages),
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ],
    }
    http = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(http, timeout=300) as response:
        message = json.load(response)["choices"][0]["message"]
    return ModelResponse(
        text=message.get("content") or "",
        tool_calls=[
            ToolCall(
                id=call["id"],
                name=call["function"]["name"],
                arguments=json.loads(call["function"]["arguments"]),
            )
            for call in message.get("tool_calls") or []
        ],
    )


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "durableflow.db"
    with open_store(target) as store:
        for name, ticket in TICKETS.items():
            live_tool_calls.clear()
            live = start(store, AGENT, local_llm, LLM_CONFIG, ticket)
            baseline = load_events(store, live.run_id)
            print(f"{name}: live run {live.run_id}, {live.steps} steps, tools {live_tool_calls}")
            print(f"  answer: {ascii(live.output)}")

            live_tool_calls.clear()
            for step in range(live.steps + 1):
                cassette = CassetteModel(baseline, from_step=step)
                if replay(store, AGENT, cassette, live.run_id, from_step=step).output != live.output:
                    print(f"  fork at step {step} gave a different answer")
                    return 1
            print(f"  recorded completions: same answer from every step 0..{live.steps}")

            for label, config in (
                ("same prompt", LLM_CONFIG),
                ("reworded prompt", LLM_REWORDED_CONFIG),
                ("weakened prompt", LLM_WEAKENED_CONFIG),
            ):
                child = fork(
                    store, AGENT, live.run_id, from_step=0, mode="offline", config=config
                )
                try:
                    resume(store, AGENT, local_llm, child)
                except DurableFlowError as exc:
                    print(f"  {label}: stopped by {type(exc).__name__}")
                findings = compare(baseline, load_events(store, child))
                print(f"  {label}: {len(findings)} findings")
                for finding in findings:
                    print(f"    {finding.kind}: {ascii(finding.detail)}")
            if live_tool_calls:
                print(f"  tools ran during replay: {live_tool_calls}")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
