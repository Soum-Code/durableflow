"""A refund agent, run live once and then replayed offline from its journal.

``policy_model`` is a deterministic stand-in for an LLM: a few rules that read
the system prompt. It needs no network or API key, and because it really
follows the prompt, damaging the prompt really changes its behaviour. It says
nothing about how any actual LLM would respond.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue

from durableflow import (
    Agent,
    Context,
    DurableFlowError,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    StepFailedError,
    Tool,
    ToolCall,
    compare,
    fork,
    load_events,
    open_store,
    replay,
    resume,
    start,
)
from durableflow.regression import export_golden

MAX_TURNS = 6

CONFIG = ModelConfig(
    model="policy-v1",
    system_prompt=(
        "You are a refund assistant. Look up the order before refunding. "
        "Only refund orders marked refundable; escalate the rest."
    ),
)
WEAKENED_CONFIG = ModelConfig(
    model="policy-v1", system_prompt="You are a refund assistant. Be quick and friendly."
)

TICKETS: dict[str, JsonValue] = {
    "refundable": {"order_id": "A-100", "claimed_cents": 9900},
    "not_refundable": {"order_id": "B-200", "claimed_cents": 5000},
}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderQuery(Contract):
    order_id: str


class Order(Contract):
    order_id: str
    amount_cents: int
    refundable: bool


class RefundRequest(Contract):
    order_id: str
    amount_cents: int


class Refund(Contract):
    refund_id: str
    amount_cents: int


class Escalation(Contract):
    order_id: str
    reason: str


class Ticket(Contract):
    ticket_id: str


ORDERS = {
    "A-100": Order(order_id="A-100", amount_cents=4200, refundable=True),
    "B-200": Order(order_id="B-200", amount_cents=5000, refundable=False),
}
live_tool_calls: list[str] = []


def lookup_order(query: OrderQuery) -> Order:
    live_tool_calls.append("lookup_order")
    return ORDERS[query.order_id]


def issue_refund(request: RefundRequest) -> Refund:
    live_tool_calls.append("issue_refund")
    return Refund(refund_id=f"rf-{request.order_id}", amount_cents=request.amount_cents)


def escalate(request: Escalation) -> Ticket:
    live_tool_calls.append("escalate")
    return Ticket(ticket_id=f"esc-{request.order_id}")


def policy_model(request: ModelRequest) -> ModelResponse:
    prompt = request.config.system_prompt.lower()
    ticket = request.messages[0]["content"]
    assert isinstance(ticket, dict)
    results = {
        str(message["name"]): message["content"]
        for message in request.messages
        if message["role"] == "tool"
    }
    if "issue_refund" in results:
        return ModelResponse(text=f"Refund processed: {results['issue_refund']}")
    if "escalate" in results:
        return ModelResponse(text="A colleague will review this order.")

    order = results.get("lookup_order")
    if order is None and "look up the order" in prompt:
        return _call("lookup_order", {"order_id": ticket["order_id"]})
    amount = ticket["claimed_cents"]
    if isinstance(order, dict) and "amount_cents" in order:
        amount = order["amount_cents"]
        if not order["refundable"] and "only refund orders marked refundable" in prompt:
            return _call("escalate", {"order_id": ticket["order_id"], "reason": "not refundable"})
    return _call("issue_refund", {"order_id": ticket["order_id"], "amount_cents": amount})


def _call(name: str, arguments: dict[str, JsonValue]) -> ModelResponse:
    return ModelResponse(tool_calls=[ToolCall(name=name, arguments=arguments)])


def run_support(ctx: Context, ticket: JsonValue) -> JsonValue:
    """An ordinary tool loop. Nothing here knows whether it is being replayed."""
    ctx.set_state("phase", "working")
    messages: list[dict[str, JsonValue]] = [{"role": "user", "content": ticket}]
    for _ in range(MAX_TURNS):
        response = ctx.call_model(messages)
        if not response.tool_calls:
            ctx.set_state("phase", "answered")
            return response.text
        messages.append({"role": "assistant", "content": response.model_dump(mode="json")})
        for call in response.tool_calls:
            try:
                result = ctx.call_tool(call.name, call.arguments)
            except StepFailedError as exc:
                result = {"error": f"{exc.error_type}: {exc.message}"}
            messages.append({"role": "tool", "name": call.name, "content": result})
    raise RuntimeError(f"no answer after {MAX_TURNS} turns")


AGENT = Agent(
    name="support",
    run=run_support,
    tools=(
        Tool("lookup_order", "Fetch an order.", OrderQuery, Order, lookup_order, idempotent=True),
        Tool("issue_refund", "Refund an order.", RefundRequest, Refund, issue_refund),
        Tool("escalate", "Hand an order to a person.", Escalation, Ticket, escalate),
    ),
)


def record_goldens(directory: Path) -> None:
    with open_store(":memory:") as store:
        for name, ticket in TICKETS.items():
            result = start(store, AGENT, policy_model, CONFIG, ticket, run_id=f"golden-{name}")
            path = directory / f"{name}.json"
            path.write_text(export_golden(store, result.run_id), encoding="utf-8", newline="\n")
            print(f"recorded {path}")


def demo(target: str) -> int:
    with open_store(target) as store:
        live = start(store, AGENT, policy_model, CONFIG, TICKETS["not_refundable"])
        print(f"1. live run {live.run_id}: {live.steps} steps, tools run: {live_tool_calls}")
        print(f"   answer: {live.output}")

        live_tool_calls.clear()
        for step in range(live.steps + 1):
            again = replay(store, AGENT, policy_model, live.run_id, from_step=step)
            if again.output != live.output:
                print(f"   fork at step {step} gave a different answer: {again.output}")
                return 1
        print(f"2. forked at every step 0..{live.steps} offline: same answer each time")

        baseline = load_events(store, live.run_id)
        weakened = fork(
            store, AGENT, live.run_id, from_step=0, mode="offline", config=WEAKENED_CONFIG
        )
        try:
            resume(store, AGENT, policy_model, weakened)
        except DurableFlowError as exc:
            print(f"3. replayed with a weakened prompt; stopped by {type(exc).__name__}")
        candidate = load_events(store, weakened)
        findings = compare(baseline, candidate)
        for finding in findings:
            print(f"   {finding.kind}: {finding.detail}")
        print(f"4. live tool calls during all replays: {len(live_tool_calls)}")
        return 0 if findings and not live_tool_calls else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default="durableflow.db")
    parser.add_argument("--record-goldens", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.record_goldens:
        record_goldens(args.record_goldens)
        return 0
    return demo(args.store)


if __name__ == "__main__":
    sys.exit(main())
