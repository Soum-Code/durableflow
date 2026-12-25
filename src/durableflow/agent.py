"""What a user supplies: an agent function, its tools, a model, and a config."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue

if TYPE_CHECKING:
    from durableflow.engine import Context


class ModelConfig(BaseModel):
    """The part of a model request that forks are allowed to change."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    system_prompt: str
    params: dict[str, JsonValue] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """A tool as the model sees it."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_schema: dict[str, JsonValue]


class ModelRequest(BaseModel):
    config: ModelConfig
    tools: list[ToolSpec]
    messages: list[dict[str, JsonValue]]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, JsonValue]
    id: str = ""


class ModelResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw: JsonValue = None
    """Provider content to echo back verbatim, such as signed thinking blocks."""


Model = Callable[[ModelRequest], ModelResponse]
"""Any callable works: a provider SDK wrapper, a local model, or a cassette."""


@dataclass(frozen=True)
class Tool:
    """A tool with a typed contract.

    ``fn`` receives a validated ``input_model`` instance and returns either an
    ``output_model`` instance or data that validates as one.
    """

    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[Any], object]
    idempotent: bool = False
    """Set only if re-running after a crash is harmless."""

    def __post_init__(self) -> None:
        if inspect.iscoroutinefunction(self.fn):
            raise TypeError(f"tool {self.name!r} is async; wrap it in a synchronous function")

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_model.model_json_schema(),
        )


@dataclass(frozen=True)
class Agent:
    """``run`` must be deterministic apart from the calls it makes on its context."""

    name: str
    run: Callable[[Context, JsonValue], JsonValue]
    tools: tuple[Tool, ...] = field(default=())

    def __post_init__(self) -> None:
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError(f"agent {self.name!r} declares duplicate tool names: {names}")

    def tool(self, name: str) -> Tool | None:
        return next((tool for tool in self.tools if tool.name == name), None)

    @property
    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self.tools]
