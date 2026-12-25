"""Deliberately broken variants of the example agent, for the CLI to load."""

from __future__ import annotations

from dataclasses import replace

from durableflow import ModelConfig, ModelRequest, ModelResponse
from examples.support_agent import AGENT, CONFIG, Contract, policy_model


class RenamedRefundRequest(Contract):
    order_id: str
    cents: int


class RefundWithoutAmount(Contract):
    refund_id: str


RENAMED_INPUT_AGENT = replace(
    AGENT,
    tools=tuple(
        replace(tool, input_model=RenamedRefundRequest) if tool.name == "issue_refund" else tool
        for tool in AGENT.tools
    ),
)
DROPPED_OUTPUT_AGENT = replace(
    AGENT,
    tools=tuple(
        replace(tool, output_model=RefundWithoutAmount) if tool.name == "issue_refund" else tool
        for tool in AGENT.tools
    ),
)
TYPO_FIXED_CONFIG = ModelConfig(
    model=CONFIG.model, system_prompt=CONFIG.system_prompt.replace("; escalate", " and escalate")
)


def always_refunds(request: ModelRequest) -> ModelResponse:
    """A model that ignores the instruction to escalate."""
    prompt = request.config.system_prompt.replace("Only refund orders marked refundable", "")
    config = request.config.model_copy(update={"system_prompt": prompt})
    return policy_model(request.model_copy(update={"config": config}))


def reworded_answer(request: ModelRequest) -> ModelResponse:
    response = policy_model(request)
    return response.model_copy(update={"text": response.text.upper()})
