from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, ConfigDict, JsonValue, computed_field, field_validator

from durableflow import (
    Agent,
    Context,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    SqlStore,
    StepFailedError,
    Tool,
    engine,
    fork,
    guard,
    load_events,
    open_store,
    replay,
    resume,
    start,
)
from durableflow.errors import (
    FrozenMissError,
    IndeterminateStepError,
    InvalidForkError,
    LiveCallBlockedError,
    ReplayDivergenceError,
    RunFinishedError,
)
from durableflow.events import EventType
from examples import support_agent
from examples.support_agent import AGENT, CONFIG, TICKETS, WEAKENED_CONFIG, policy_model

PLAIN = ModelConfig(model="none", system_prompt="")


class Number(BaseModel):
    n: int


class Crash(BaseException):
    """Stands in for the process dying: nothing gets to run cleanup code."""


def no_model(_: ModelRequest) -> ModelResponse:
    raise AssertionError("the model must not be called")


def number_agent(
    run: Callable[[Context, JsonValue], JsonValue],
    fn: Callable[[Any], object],
    *,
    idempotent: bool = False,
    description: str = "",
) -> Agent:
    return Agent("numbers", run, (Tool("t", description, Number, Number, fn, idempotent),))


def test_fork_at_every_step_runs_offline(store: SqlStore) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    parent = load_events(store, live.run_id)
    support_agent.live_tool_calls.clear()
    for step in range(live.steps + 1):
        child = fork(store, AGENT, live.run_id, from_step=step, mode="offline")
        copied = load_events(store, child)[:-1]
        assert [event.hash for event in copied] == [event.hash for event in parent[: len(copied)]]
        result = resume(store, AGENT, policy_model, child)
        assert (result.output, result.steps, result.replayed_steps) == (
            live.output,
            live.steps,
            step,
        )
    assert support_agent.live_tool_calls == []
    assert load_events(store, live.run_id) == parent


@pytest.mark.parametrize("step", [-1, 99])
def test_fork_outside_the_run_is_rejected(store: SqlStore, step: int) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    with pytest.raises(InvalidForkError):
        fork(store, AGENT, live.run_id, from_step=step, mode="offline")


def test_new_prompt_applies_only_after_the_fork(store: SqlStore) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    seen: list[str] = []

    def spy(request: ModelRequest) -> ModelResponse:
        seen.append(request.config.system_prompt)
        return policy_model(request)

    # Step 3 is the second model call; the first keeps its recorded answer.
    replay(store, AGENT, spy, live.run_id, from_step=3, config=WEAKENED_CONFIG)
    assert set(seen) == {WEAKENED_CONFIG.system_prompt}


def test_nested_fork_finds_responses_in_older_ancestors(store: SqlStore) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["not_refundable"])
    child = fork(store, AGENT, live.run_id, from_step=0, mode="offline", config=WEAKENED_CONFIG)
    with pytest.raises(FrozenMissError):
        resume(store, AGENT, policy_model, child)
    assert replay(store, AGENT, policy_model, child, config=CONFIG).output == live.output


def test_identical_calls_get_their_own_responses_in_order(store: SqlStore) -> None:
    responses: list[object] = [{"n": "bad"}, RuntimeError("flaky"), {"n": 1}, {"n": 2}]

    def tool(_: Number) -> object:
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        seen: list[JsonValue] = []
        for _attempt in range(4):
            try:
                seen.append(ctx.call_tool("t", {"n": 0}))
            except StepFailedError as exc:
                seen.append(exc.error_type)
        return seen

    agent = number_agent(run, tool)
    live = start(store, agent, no_model, PLAIN, None)
    assert live.output == ["ResponseSchemaMismatch", "RuntimeError", {"n": 1}, {"n": 2}]
    for step in range(5):
        assert replay(store, agent, no_model, live.run_id, from_step=step).output == live.output


def test_unrecorded_call_aborts_even_if_the_agent_swallows_it(store: SqlStore) -> None:
    extra: list[dict[str, JsonValue]] = []

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        for arguments in extra:
            try:
                ctx.call_tool("t", arguments)
            except Exception:
                pass
        return "done"

    agent = number_agent(run, lambda n: n)
    live = start(store, agent, no_model, PLAIN, None)
    extra.append({"n": 7})
    child = fork(store, agent, live.run_id, from_step=0, mode="offline")
    with pytest.raises(FrozenMissError, match="call #1 of t"):
        resume(store, agent, no_model, child)
    assert load_events(store, child)[-1].type is EventType.RUN_FAILED


@pytest.mark.parametrize("arguments", [{"n": "5"}, {}])
def test_bad_arguments_never_reach_the_tool(
    store: SqlStore, arguments: dict[str, JsonValue]
) -> None:
    def run(ctx: Context, _: JsonValue) -> JsonValue:
        return ctx.call_tool("t", arguments)

    def tool(_: Number) -> object:
        raise AssertionError("must not run")

    with pytest.raises(StepFailedError) as caught:
        start(store, number_agent(run, tool), no_model, PLAIN, None)
    assert caught.value.error_type == "RequestSchemaMismatch"


def test_crash_between_steps_resumes_without_repeating_work(store: SqlStore) -> None:
    executed: list[int] = []
    crash = [True]

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        ctx.call_tool("t", {"n": 1})
        if crash:
            raise Crash
        return ctx.call_tool("t", {"n": 2})

    def tool(number: Number) -> Number:
        executed.append(number.n)
        return number

    agent = number_agent(run, tool)
    with pytest.raises(Crash):
        start(store, agent, no_model, PLAIN, None, run_id="r")
    crash.clear()
    result = resume(store, agent, no_model, "r")
    assert (result.output, result.replayed_steps, executed) == ({"n": 2}, 1, [1, 2])
    with pytest.raises(RunFinishedError):
        resume(store, agent, no_model, "r")


@pytest.mark.parametrize("idempotent", [False, True])
def test_crash_inside_a_tool(store: SqlStore, idempotent: bool) -> None:
    crash = [True]

    def tool(number: Number) -> Number:
        if crash:
            raise Crash
        return number

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        return ctx.call_tool("t", {"n": 1})

    agent = number_agent(run, tool, idempotent=idempotent)
    with pytest.raises(Crash):
        start(store, agent, no_model, PLAIN, None, run_id="r")
    crash.clear()
    if idempotent:
        assert resume(store, agent, no_model, "r").output == {"n": 1}
        return
    for _attempt in range(2):  # refusing must not finish the run
        with pytest.raises(IndeterminateStepError):
            resume(store, agent, no_model, "r")
    child = fork(store, agent, "r", from_step=0, mode="live")
    assert resume(store, agent, no_model, child).output == {"n": 1}


def test_killed_process_leaves_a_resumable_journal(tmp_path: Path) -> None:
    script = (
        "import os, sys\n"
        "from durableflow import open_store, start\n"
        "from examples import support_agent as s\n"
        "def model(request):\n"
        "    if len(request.messages) > 1: os._exit(9)\n"
        "    return s.policy_model(request)\n"
        "start(open_store(sys.argv[1]), s.AGENT, model, s.CONFIG, s.TICKETS['refundable'],"
        " run_id='r')\n"
    )
    path = str(tmp_path / "j.db")
    root = Path(__file__).parent.parent
    assert subprocess.run([sys.executable, "-c", script, path], cwd=root).returncode == 9
    with open_store(path) as store:
        result = resume(store, AGENT, policy_model, "r")
    assert result.replayed_steps == 4  # three finished steps and the interrupted model call
    assert "rf-A-100" in str(result.output)


def test_interrupted_offline_fork_stays_offline(store: SqlStore) -> None:
    executed: list[int] = []
    crash: list[bool] = []

    def tool(number: Number) -> Number:
        executed.append(number.n)
        return number

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        if crash:
            raise Crash
        return ctx.call_tool("t", {"n": 1})

    agent = number_agent(run, tool)
    live = start(store, agent, no_model, PLAIN, None)
    child = fork(store, agent, live.run_id, from_step=0, mode="offline")
    crash.append(True)
    with pytest.raises(Crash):
        resume(store, agent, no_model, child)
    crash.clear()
    assert resume(store, agent, no_model, child).output == {"n": 1}
    assert executed == [1]


def test_changed_agent_code_is_a_divergence_and_not_fatal(store: SqlStore) -> None:
    script: list[int] = [1, 2]
    crash = [True]

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        for n in script:
            ctx.call_tool("t", {"n": n})
        if crash:
            raise Crash
        return "done"

    agent = number_agent(run, lambda n: n)
    with pytest.raises(Crash):
        start(store, agent, no_model, PLAIN, None, run_id="r")
    crash.clear()
    for changed in ([1, 3], [1]):  # a different call, then ending too early
        script[:] = changed
        with pytest.raises(ReplayDivergenceError):
            resume(store, agent, no_model, "r")
    with pytest.raises(ReplayDivergenceError, match="tools of agent"):
        resume(store, number_agent(run, lambda n: n, description="new"), no_model, "r")
    script[:] = [1, 2]
    assert resume(store, agent, no_model, "r").output == "done"


def connect_by_name() -> None:
    socket.create_connection(("api.example.com", 443), timeout=1)


def connect_by_address() -> None:
    socket.create_connection(("192.0.2.1", 443), timeout=1)


def connect_async_by_name() -> None:
    asyncio.run(asyncio.wait_for(asyncio.open_connection("api.example.com", 443), 1))


def connect_async_by_address() -> None:
    asyncio.run(asyncio.wait_for(asyncio.open_connection("192.0.2.1", 443), 1))


@pytest.mark.parametrize(
    "connect",
    [connect_by_name, connect_by_address, connect_async_by_name, connect_async_by_address],
)
def test_offline_model_cannot_reach_the_network(
    store: SqlStore, connect: Callable[[], None]
) -> None:
    def online_model(_: ModelRequest) -> ModelResponse:
        try:
            connect()
        except Exception:  # SDKs wrap and hide transport errors
            pass
        return ModelResponse(text="made it out")

    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    with pytest.raises(LiveCallBlockedError):
        replay(store, AGENT, online_model, live.run_id)


def test_offline_model_cannot_reuse_an_open_connection(
    store: SqlStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        socket.create_connection(server.getsockname(), timeout=5) as pooled,
        server.accept()[0] as peer,
    ):
        peer.settimeout(0.2)

        def pooled_model(_: ModelRequest) -> ModelResponse:
            pooled.sendall(b"prompt")
            return ModelResponse(text="made it out")

        # Opened before the replay; now treat its peer as an external host.
        monkeypatch.setattr(guard, "_is_local", lambda host: False)
        with pytest.raises(LiveCallBlockedError):
            replay(store, AGENT, pooled_model, live.run_id)
        with pytest.raises(TimeoutError):
            peer.recv(1)


def test_offline_async_model_cannot_reuse_an_open_connection(
    store: SqlStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    with asyncio.Runner() as runner, socket.create_server(("127.0.0.1", 0)) as server:
        host, port = server.getsockname()
        _, writer = runner.run(asyncio.open_connection(host, port))

        async def send() -> None:
            writer.write(b"prompt")
            await writer.drain()

        def pooled_model(_: ModelRequest) -> ModelResponse:
            try:
                runner.run(send())
            except Exception:
                pass
            return ModelResponse(text="made it out")

        with monkeypatch.context() as patch:
            patch.setattr(guard, "_is_local", lambda host: False)
            with pytest.raises(LiveCallBlockedError):
                replay(store, AGENT, pooled_model, live.run_id)
        writer.close()


def test_recorded_output_need_not_parse_as_its_own_model(store: SqlStore) -> None:
    class Doubled(BaseModel):
        model_config = ConfigDict(extra="forbid")
        n: int

        @computed_field  # type: ignore[prop-decorator]
        @property
        def double(self) -> int:
            return self.n * 2

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        return ctx.call_tool("t", {"n": 1})

    agent = Agent("doubler", run, (Tool("t", "", Number, Doubled, lambda q: {"n": q.n}),))
    live = start(store, agent, no_model, PLAIN, None)
    assert replay(store, agent, no_model, live.run_id).output == {"n": 1, "double": 2}


class Price(BaseModel):
    n: int

    @field_validator("n", mode="before")
    @classmethod
    def unwrap(cls, value: Any) -> Any:
        return value["amount"]  # TypeError or KeyError, which Pydantic does not wrap


@pytest.mark.parametrize("broken", ["input", "output"])
def test_exception_inside_a_validator_is_a_recorded_failure(store: SqlStore, broken: str) -> None:
    def run(ctx: Context, _: JsonValue) -> JsonValue:
        try:
            ctx.call_tool("t", {"n": 1})
        except StepFailedError as exc:
            ctx.set_state("failed", exc.error_type)
            return exc.error_type
        return "ok"

    given: type[BaseModel] = Price if broken == "input" else Number
    returned: type[BaseModel] = Price if broken == "output" else Number
    agent = Agent("prices", run, (Tool("t", "", given, returned, lambda _: {"n": None}),))
    live = start(store, agent, no_model, PLAIN, None)
    assert live.output == {"input": "RequestSchemaMismatch", "output": "ResponseSchemaMismatch"}[
        broken
    ]
    assert replay(store, agent, no_model, live.run_id).output == live.output


def test_interrupted_tool_cannot_be_swallowed(store: SqlStore) -> None:
    def tool(_: Number) -> Number:
        raise SystemExit

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        try:
            ctx.call_tool("t", {"n": 1})
        except SystemExit:
            pass
        return "done"

    with pytest.raises(IndeterminateStepError):
        start(store, number_agent(run, tool), no_model, PLAIN, None, run_id="r")
    assert load_events(store, "r")[-1].type is EventType.TOOL_CALLED


def test_arguments_that_are_not_yet_json_match_their_recording(store: SqlStore) -> None:
    class Prices(BaseModel):
        prices: dict[str, int]

    counter = iter(range(9))

    def run(ctx: Context, _: JsonValue) -> JsonValue:
        arguments: Any = {"prices": {9: 1, 10: 1}}  # sorts differently as integers and as text
        return [ctx.call_tool("t", arguments), ctx.call_tool("t", arguments)]

    agent = Agent("prices", run, (Tool("t", "", Prices, Number, lambda _: {"n": next(counter)}),))
    live = start(store, agent, no_model, PLAIN, None)
    assert live.output == [{"n": 0}, {"n": 1}]
    assert replay(store, agent, no_model, live.run_id).output == live.output


def test_loopback_stays_open_offline(store: SqlStore) -> None:
    live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
    with socket.create_server(("127.0.0.1", 0)) as server:

        def local_model(request: ModelRequest) -> ModelResponse:
            socket.create_connection(server.getsockname(), timeout=5).close()
            return policy_model(request)

        assert replay(store, AGENT, local_model, live.run_id).output == live.output


def test_async_tools_are_rejected_up_front() -> None:
    async def fetch(_: Number) -> Number:
        return Number(n=1)

    with pytest.raises(TypeError, match="is async"):
        Tool("t", "", Number, Number, fetch)


def test_spans_cover_executed_steps_without_payloads(
    store: SqlStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(engine, "_tracer", provider.get_tracer("test"))
    result = start(store, AGENT, policy_model, CONFIG, TICKETS["not_refundable"])
    spans = exporter.get_finished_spans()
    assert [span.name for span in spans].count("durableflow.step") == result.steps - 2  # not state
    assert spans[-1].name == "durableflow.run"
    with pytest.raises(FrozenMissError):
        replay(store, AGENT, policy_model, result.run_id, config=WEAKENED_CONFIG)
    failed = exporter.get_finished_spans()[-1]
    assert failed.status.description == "FrozenMissError"
    assert not any("B-200" in span.to_json() for span in exporter.get_finished_spans())
