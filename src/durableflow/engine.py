"""Start, resume, fork and replay runs.

Resuming re-executes the agent function from the top. Steps already in the
journal are checked against it and answered from it; the first step past the
end of the journal is where real execution continues.
"""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Literal, NoReturn

from opentelemetry import trace
from pydantic import JsonValue

from durableflow.agent import Agent, Model, ModelConfig, ModelRequest, ModelResponse, Tool
from durableflow.errors import (
    DurableFlowError,
    FrozenMissError,
    IndeterminateStepError,
    InvalidForkError,
    JournalCorruptError,
    LiveCallBlockedError,
    ReplayDivergenceError,
    RunFinishedError,
    StepFailedError,
    StoreError,
)
from durableflow.events import (
    TERMINAL,
    Event,
    EventType,
    Payload,
    RecordedStep,
    RunRecord,
    StepKind,
    canonical_json,
    next_event,
    normalise,
    recorded_steps,
    utc_now,
    verify_chain,
)
from durableflow.guard import block_network
from durableflow.store import SqlStore

Mode = Literal["live", "offline"]
Outcome = tuple[EventType, Payload]

REQUEST_MISMATCH = "RequestSchemaMismatch"
RESPONSE_MISMATCH = "ResponseSchemaMismatch"
UNKNOWN_TOOL = "UnknownTool"
CONTRACT_ERRORS = frozenset({REQUEST_MISMATCH, RESPONSE_MISMATCH, UNKNOWN_TOOL})

# Failures where the tool itself was never reached, so nothing was recorded
# that could stand in for its response.
_NOT_A_RESPONSE = frozenset({REQUEST_MISMATCH, UNKNOWN_TOOL, FrozenMissError.__name__})

# Problems with resuming, not with the run. Recording run_failed for these
# would permanently finish a run that corrected code could still resume.
_RESUMABLE_ERRORS = (StoreError, ReplayDivergenceError, IndeterminateStepError)

_tracer = trace.get_tracer("durableflow")


@dataclass(frozen=True)
class RunResult:
    run_id: str
    output: JsonValue
    steps: int
    replayed_steps: int


def _start_span(name: str) -> AbstractContextManager[trace.Span]:
    # By default a span records the text of any exception that passes through
    # it, and ours quote prompts and tool arguments.
    return _tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    )


def tool_key(request: Payload) -> str:
    """Identity of a tool call: its name and exact arguments."""
    return canonical_json([request["name"], request["arguments"]])


def _failure(type_: EventType, error_type: str, message: str) -> Outcome:
    return type_, {"error_type": error_type, "message": message}


def _tool_failure(error_type: str, message: str) -> Outcome:
    return _failure(EventType.TOOL_FAILED, error_type, message)


def input_error(tool: Tool, arguments: JsonValue) -> str | None:
    """Why ``arguments`` violate the tool's input contract, or ``None``."""
    try:
        tool.input_model.model_validate_json(canonical_json(arguments), strict=True)
    except Exception as exc:  # Pydantic passes some validators' errors through
        return f"arguments for {tool.name}: {exc}"
    return None


def _call_live(tool: Tool, arguments: JsonValue) -> Outcome:
    parsed = tool.input_model.model_validate_json(canonical_json(arguments), strict=True)
    try:
        raw = tool.fn(parsed)
    except Exception as exc:
        return _tool_failure(type(exc).__name__, str(exc))
    try:
        output = normalise(tool.output_model.model_validate(raw).model_dump(mode="json", by_alias=True))
    except Exception as exc:  # as above, and NaN
        return _tool_failure(RESPONSE_MISMATCH, f"response of {tool.name}: {exc}")
    return EventType.TOOL_RESPONDED, {"output": output}


class _FrozenTools:
    """Recorded tool outcomes; the nth identical call gets the nth outcome.

    Every call keeps its slot, even one with no usable response, so that slots
    line up with the call counts of the run being replayed.
    """

    def __init__(self, journals: Sequence[Sequence[Event]]) -> None:
        self._journals: list[defaultdict[str, list[Outcome | None]]] = []
        for events in journals:
            slots: defaultdict[str, list[Outcome | None]] = defaultdict(list)
            for step in recorded_steps(events):
                if step.kind is StepKind.TOOL:
                    outcome = step.outcome
                    usable = (
                        outcome is not None
                        and outcome.payload.get("error_type") not in _NOT_A_RESPONSE
                    )
                    slots[tool_key(step.request)].append(
                        (outcome.type, outcome.payload) if outcome and usable else None
                    )
            self._journals.append(slots)

    def _find(self, key: str, occurrence: int) -> Outcome | None:
        """The outcome from the nearest ancestor that recorded this occurrence."""
        for slots in self._journals:
            outcomes = slots.get(key, [])
            if occurrence < len(outcomes) and (outcome := outcomes[occurrence]) is not None:
                return outcome
        return None

    def call(self, tool: Tool, arguments: JsonValue, occurrence: int) -> Outcome:
        outcome = self._find(tool_key({"name": tool.name, "arguments": arguments}), occurrence)
        if outcome is None:
            raise FrozenMissError(
                f"no recorded response for call #{occurrence + 1} of "
                f"{tool.name}({canonical_json(arguments)})"
            )
        # Not re-validated: serialised output need not parse as its own model
        # (computed fields, custom serialisers). The gate compares schemas.
        return outcome


class Context:
    """The agent's only door to the outside world. Every call is one step."""

    def __init__(
        self,
        store: SqlStore,
        run_id: str,
        agent: Agent,
        model: Model,
        config: ModelConfig,
        events: Sequence[Event],
        frozen: _FrozenTools | None,
        blocked_hosts: Sequence[str],
    ) -> None:
        self._store = store
        self._run_id = run_id
        self._agent = agent
        self._model = model
        self._config = config
        self._last = events[-1]
        self._recorded = recorded_steps(events)
        self._frozen = frozen
        self._blocked_hosts = blocked_hosts
        self._next_step = 0
        self._tool_calls: Counter[str] = Counter()
        self._abort_error: DurableFlowError | None = None

    def call_model(self, messages: Sequence[dict[str, JsonValue]]) -> ModelResponse:
        """Ask the model for the next move, given the conversation so far."""

        def perform(request: Payload) -> Outcome:
            try:
                response = self._model(
                    ModelRequest.model_validate(
                        {
                            "config": self._config,
                            "tools": self._agent.specs,
                            "messages": normalise(request["messages"]),
                        }
                    )
                )
                checked = ModelResponse.model_validate(response)
                return EventType.MODEL_RESPONDED, normalise(checked.model_dump(mode="json"))
            except DurableFlowError:
                raise  # cassette miss or blocked connection: abort, do not retry
            except Exception as exc:
                return _failure(EventType.MODEL_FAILED, type(exc).__name__, str(exc))

        payload = self._call(StepKind.MODEL, {"messages": list(messages)}, perform)
        return ModelResponse.model_validate(payload)

    def call_tool(self, name: str, arguments: dict[str, JsonValue]) -> JsonValue:
        """Call a tool. Raises :class:`StepFailedError` if the tool failed."""
        tool = self._agent.tool(name)

        def perform(request: Payload) -> Outcome:
            if tool is None:
                return _tool_failure(UNKNOWN_TOOL, f"agent has no tool named {name!r}")
            problem = input_error(tool, request["arguments"])
            if problem is not None:
                return _tool_failure(REQUEST_MISMATCH, problem)
            if self._frozen is None:
                return _call_live(tool, request["arguments"])
            occurrence = self._tool_calls[tool_key(request)] - 1
            return self._frozen.call(tool, request["arguments"], occurrence)

        request: Payload = normalise({"name": name, "arguments": arguments})
        self._tool_calls[tool_key(request)] += 1
        may_rerun = self._frozen is not None or tool is None or tool.idempotent
        return self._call(StepKind.TOOL, request, perform, may_rerun=may_rerun)["output"]

    def set_state(self, key: str, value: JsonValue) -> None:
        """Journal a state transition."""
        request: Payload = normalise({"key": key, "value": value})
        if self._match(StepKind.STATE, request) is None:
            self._append(EventType.STATE_CHANGED, request, self._next_step)
        self._next_step += 1

    def _call(
        self,
        kind: StepKind,
        request: Payload,
        perform: Callable[[Payload], Outcome],
        *,
        may_rerun: bool = True,
    ) -> Payload:
        request = normalise(request)
        recorded = self._match(kind, request)
        step = self._next_step
        self._next_step += 1

        if recorded is not None and recorded.outcome is not None:
            return self._unwrap(step, kind, recorded.outcome.type, recorded.outcome.payload)
        if recorded is None:
            called = EventType.MODEL_CALLED if kind is StepKind.MODEL else EventType.TOOL_CALLED
            self._append(called, request, step)
        elif not may_rerun:
            self._abort(
                IndeterminateStepError(
                    f"step {step} called {request['name']} but its outcome was never recorded, so "
                    "it may or may not have taken effect. Check the external system, then fork at "
                    f"step {step}, or mark the tool idempotent."
                )
            )

        with _start_span("durableflow.step") as span:
            span.set_attribute("durableflow.run_id", self._run_id)
            span.set_attribute("durableflow.step", step)
            span.set_attribute("durableflow.kind", kind.value)
            if kind is StepKind.TOOL:
                span.set_attribute("durableflow.tool", str(request["name"]))
            aborted: DurableFlowError | None = None
            try:
                type_, payload = perform(request)
            except DurableFlowError as exc:
                aborted = exc
                failed = EventType.MODEL_FAILED if kind is StepKind.MODEL else EventType.TOOL_FAILED
                type_, payload = _failure(failed, type(exc).__name__, str(exc))
            except BaseException:
                # Interrupted, so the outcome is unknown. An agent that catches
                # this must not go on to write past the unfinished step.
                self._abort_error = IndeterminateStepError(f"step {step} was interrupted")
                raise
            self._append(type_, payload, step)
            if "error_type" in payload:
                span.set_status(trace.StatusCode.ERROR, str(payload["error_type"]))
        if aborted is not None:
            self._abort(aborted)
        self._check_not_aborted()
        return self._unwrap(step, kind, type_, normalise(payload))

    def _match(self, kind: StepKind, request: Payload) -> RecordedStep | None:
        """The journal's record of the next step, or ``None`` past its end."""
        self._check_not_aborted()
        if self._next_step >= len(self._recorded):
            return None
        recorded = self._recorded[self._next_step]
        expected, actual = canonical_json(recorded.request), canonical_json(request)
        if recorded.kind != kind or expected != actual:
            self._abort(
                ReplayDivergenceError(
                    f"step {self._next_step}: journal has {recorded.kind} {expected}, "
                    f"agent produced {kind} {actual}"
                )
            )
        return recorded

    @staticmethod
    def _unwrap(step: int, kind: StepKind, type_: EventType, payload: Payload) -> Payload:
        if type_ in (EventType.MODEL_FAILED, EventType.TOOL_FAILED):
            raise StepFailedError(step, kind, str(payload["error_type"]), str(payload["message"]))
        return payload

    def _append(self, type_: EventType, payload: Payload, step: int | None) -> None:
        event = next_event(self._last, type_, payload, step)
        try:
            self._store.append(self._run_id, event)
        except StoreError as exc:
            self._abort(exc)
        self._last = event

    def _abort(self, error: DurableFlowError) -> NoReturn:
        # Remembered so an agent's broad ``except Exception`` cannot hide it.
        self._abort_error = error
        raise error

    def _check_not_aborted(self) -> None:
        if self._abort_error is None and self._blocked_hosts:
            self._abort_error = LiveCallBlockedError(
                f"offline replay attempted external connections: {sorted(set(self._blocked_hosts))}"
            )
        if self._abort_error is not None:
            raise self._abort_error

    def execute(self, input_: JsonValue) -> RunResult:
        """Run the agent to its end and journal how it ended."""
        output: JsonValue = None
        error: Exception | None = None
        try:
            output = normalise(self._agent.run(self, input_))
            self._check_not_aborted()
        except Exception as exc:
            error = self._abort_error or exc
        if self._next_step < len(self._recorded) and not isinstance(error, _RESUMABLE_ERRORS):
            divergence = ReplayDivergenceError(
                f"agent ended after {self._next_step} steps but the journal has "
                f"{len(self._recorded)}"
            )
            divergence.__cause__ = error
            error = divergence
        if error is not None:
            if not isinstance(error, _RESUMABLE_ERRORS):
                _, payload = _failure(EventType.RUN_FAILED, type(error).__name__, str(error))
                self._append(EventType.RUN_FAILED, payload, None)
            raise error
        self._append(EventType.RUN_COMPLETED, {"output": output}, None)
        return RunResult(self._run_id, output, self._next_step, len(self._recorded))


def load_events(store: SqlStore, run_id: str) -> list[Event]:
    """Read a run's journal and verify its integrity."""
    store.get_run(run_id)
    events = store.read_events(run_id)
    verify_chain(events)
    return events


def tool_contracts(agent: Agent) -> list[JsonValue]:
    """What the journal records about each tool: its spec and output schema."""
    return [
        normalise(
            {
                **tool.spec.model_dump(mode="json"),
                "output_schema": tool.output_model.model_json_schema(mode="serialization"),
            }
        )
        for tool in agent.tools
    ]


def _setup_payload(agent: Agent, config: ModelConfig, mode: Mode) -> Payload:
    return {
        "config": normalise(config.model_dump(mode="json")),
        "tools": tool_contracts(agent),
        "mode": mode,
    }


def current_setup(events: Sequence[Event]) -> Payload:
    """The config, tool contracts and mode in force at the end of ``events``."""
    for event in reversed(events):
        if event.type in (EventType.RUN_FORKED, EventType.RUN_STARTED):
            return event.payload
    raise JournalCorruptError("journal has no run_started event")


def current_config(events: Sequence[Event]) -> ModelConfig:
    return ModelConfig.model_validate(current_setup(events)["config"])


def _ancestor_journals(store: SqlStore, run: RunRecord) -> list[list[Event]]:
    journals: list[list[Event]] = []
    while run.parent_run_id is not None:
        journals.append(load_events(store, run.parent_run_id))
        run = store.get_run(run.parent_run_id)
    return journals


def start(
    store: SqlStore,
    agent: Agent,
    model: Model,
    config: ModelConfig,
    input_: JsonValue,
    *,
    run_id: str | None = None,
) -> RunResult:
    """Start a new live run and drive it to completion."""
    run = RunRecord(run_id=run_id or uuid.uuid4().hex, agent=agent.name, created_at=utc_now())
    payload: Payload = {"input": normalise(input_), **_setup_payload(agent, config, "live")}
    store.create_run(run, [next_event(None, EventType.RUN_STARTED, payload)])
    return resume(store, agent, model, run.run_id)


def resume(store: SqlStore, agent: Agent, model: Model, run_id: str) -> RunResult:
    """Continue an unfinished run from the end of its journal.

    The journal says whether the run is live or offline; callers cannot choose,
    so an interrupted offline fork can never be resumed into real tool calls.
    Offline runs answer tool calls from their ancestors' recorded responses and
    block external network access.
    """
    run = store.get_run(run_id)
    _check_agent(run, agent)
    events = load_events(store, run_id)
    if events[-1].type in TERMINAL:
        raise RunFinishedError(f"run {run_id} already ended with {events[-1].type}; fork it instead")
    setup = current_setup(events)
    if setup["tools"] != tool_contracts(agent):
        raise ReplayDivergenceError(
            f"the tools of agent {agent.name!r} changed since run {run_id} was recorded; "
            "fork the run to continue it with the new tools"
        )
    offline = setup["mode"] == "offline"
    frozen = _FrozenTools(_ancestor_journals(store, run)) if offline else None
    guard: AbstractContextManager[list[str]] = block_network() if offline else nullcontext([])
    with guard as blocked, _start_span("durableflow.run") as span:
        span.set_attribute("durableflow.run_id", run_id)
        span.set_attribute("durableflow.agent", agent.name)
        span.set_attribute("durableflow.mode", str(setup["mode"]))
        context = Context(
            store, run_id, agent, model, current_config(events), events, frozen, blocked
        )
        try:
            return context.execute(normalise(events[0].payload["input"]))
        except Exception as exc:
            span.set_status(trace.StatusCode.ERROR, type(exc).__name__)
            raise


def fork(
    store: SqlStore,
    agent: Agent,
    run_id: str,
    *,
    from_step: int,
    mode: Mode,
    config: ModelConfig | None = None,
) -> str:
    """Branch a run, keeping its first ``from_step`` steps. Returns the new id.

    ``mode`` is permanent for the fork: ``offline`` answers tools from recorded
    responses, ``live`` executes them for real.

    ``config`` takes effect from ``from_step`` onward; ``None`` keeps the
    parent's. The parent run is never modified.
    """
    parent = store.get_run(run_id)
    _check_agent(parent, agent)
    events = load_events(store, run_id)
    completed = sum(step.outcome is not None for step in recorded_steps(events))
    if not 0 <= from_step <= completed:
        raise InvalidForkError(f"run {run_id} can be forked at steps 0..{completed}, not {from_step}")
    prefix: list[Event] = []
    for event in events:
        if event.type in TERMINAL or (event.step is not None and event.step >= from_step):
            break
        prefix.append(event)
    child = RunRecord(
        run_id=uuid.uuid4().hex,
        agent=agent.name,
        parent_run_id=run_id,
        fork_step=from_step,
        created_at=utc_now(),
    )
    payload: Payload = {
        "parent_run_id": run_id,
        "from_step": from_step,
        **_setup_payload(agent, config or current_config(prefix), mode),
    }
    store.create_run(child, [*prefix, next_event(prefix[-1], EventType.RUN_FORKED, payload)])
    return child.run_id


def replay(
    store: SqlStore,
    agent: Agent,
    model: Model,
    run_id: str,
    *,
    from_step: int = 0,
    config: ModelConfig | None = None,
) -> RunResult:
    """Fork a run and finish the fork offline against frozen tool responses."""
    child = fork(store, agent, run_id, from_step=from_step, mode="offline", config=config)
    return resume(store, agent, model, child)


def _check_agent(run: RunRecord, agent: Agent) -> None:
    if run.agent != agent.name:
        raise ReplayDivergenceError(
            f"run {run.run_id} belongs to agent {run.agent!r}, not {agent.name!r}"
        )
