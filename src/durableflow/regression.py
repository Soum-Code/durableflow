"""Replay golden runs offline against the current code and report what changed."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, JsonValue

from durableflow.agent import Agent, Model, ModelConfig, ModelRequest, ModelResponse
from durableflow.engine import (
    CONTRACT_ERRORS,
    current_setup,
    fork,
    load_events,
    resume,
    tool_contracts,
    tool_key,
)
from durableflow.errors import (
    CassetteMissError,
    DurableFlowError,
    JournalCorruptError,
    LiveCallBlockedError,
    ReplayDivergenceError,
)
from durableflow.events import (
    TERMINAL,
    Event,
    EventType,
    Payload,
    RunRecord,
    StepKind,
    canonical_json,
    recorded_steps,
    verify_chain,
)
from durableflow.store import SqliteStore, SqlStore


class FindingKind(StrEnum):
    TOOL_SELECTION_DRIFT = "tool_selection_drift"
    SCHEMA_MISMATCH = "schema_mismatch"
    OUTPUT_REGRESSION = "output_regression"
    REPLAY_DIVERGENCE = "replay_divergence"
    LIVE_CALL_BLOCKED = "live_call_blocked"
    STALE_RECORDING = "stale_recording"


class Finding(BaseModel):
    kind: FindingKind
    step: int | None
    detail: str


class GoldenResult(BaseModel):
    golden: str
    config_changed: bool
    findings: list[Finding]


class Report(BaseModel):
    results: list[GoldenResult]

    @property
    def status(self) -> Literal["passed", "regressed", "stale"]:
        """``stale`` means only that completions must be re-recorded."""
        kinds = {finding.kind for result in self.results for finding in result.findings}
        if not kinds:
            return "passed"
        return "stale" if kinds == {FindingKind.STALE_RECORDING} else "regressed"


class GoldenRun(BaseModel):
    """A finished run, exported for version control."""

    format: Literal[1] = 1
    run: RunRecord
    events: list[Event]


class CassetteModel:
    """Answers model requests from completions recorded in a journal.

    It proves nothing about how a model would respond to a changed request; it
    can only report that the request changed.
    """

    def __init__(self, events: Sequence[Event], *, from_step: int = 0) -> None:
        self._requests: list[Payload] = []
        self._responses: defaultdict[str, deque[Event]] = defaultdict(deque)
        self._calls = 0
        steps = recorded_steps(events)
        setup: Payload = {}
        for event in events:
            if event.type in (EventType.RUN_STARTED, EventType.RUN_FORKED):
                setup = event.payload
            elif event.type is EventType.MODEL_CALLED and event.step is not None:
                outcome = steps[event.step].outcome
                if event.step < from_step or outcome is None:
                    continue
                request = ModelRequest.model_validate(
                    {**setup, "messages": event.payload["messages"]}
                ).model_dump(mode="json")
                self._requests.append(request)
                self._responses[canonical_json(request)].append(outcome)

    def __call__(self, request: ModelRequest) -> ModelResponse:
        actual = request.model_dump(mode="json")
        position = self._calls
        self._calls += 1
        responses = self._responses.get(canonical_json(actual))
        if responses:
            outcome = responses.popleft()
            if outcome.type is EventType.MODEL_FAILED:
                # The journal keeps only the exception's class name, so raise
                # one with that name: the agent then sees the same failure.
                name, message = outcome.payload["error_type"], outcome.payload["message"]
                raise type(str(name), (Exception,), {})(message)
            return ModelResponse.model_validate(outcome.payload)
        if position < len(self._requests):
            expected = self._requests[position]
            changed = _changed_fields(expected, actual)
        else:
            changed = ["the recording has no further model calls"]
        raise CassetteMissError(
            f"no recorded completion for model call {position}; changed: {'; '.join(changed)}"
        )


def _changed_fields(expected: Payload, actual: Payload) -> list[str]:
    changed = []
    for name in ("config", "tools", "messages"):
        before, after = canonical_json(expected[name]), canonical_json(actual[name])
        if before != after:
            changed.append(f"{name} was {before} now {after}")
    return changed or ["nothing; the recorded completion was already used"]


def export_golden(store: SqlStore, run_id: str) -> str:
    """Serialise a finished run as a golden file."""
    events = load_events(store, run_id)
    if events[-1].type not in TERMINAL:
        raise DurableFlowError(f"run {run_id} has not finished, so it cannot be a golden run")
    setup, used = "", set()
    for event in events:
        if event.type in (EventType.RUN_STARTED, EventType.RUN_FORKED):
            setup = canonical_json([event.payload["config"], event.payload["tools"]])
        elif event.type is EventType.MODEL_CALLED:
            used.add(setup)
    if len(used) > 1:
        raise DurableFlowError(
            f"run {run_id} used more than one prompt, model or tool set, but the gate replays a "
            "golden run with a single one; record a run from the start instead"
        )
    golden = GoldenRun(run=store.get_run(run_id), events=events)
    # The json module, unlike Pydantic's writer and parser, round-trips lone
    # surrogates, which real tool output can contain (Windows file names).
    return json.dumps(golden.model_dump(), indent=2) + "\n"


def load_golden(path: Path) -> GoldenRun:
    try:
        golden = GoldenRun.model_validate(json.loads(path.read_text(encoding="utf-8")))
        verify_chain(golden.events)
    except (OSError, ValueError, JournalCorruptError) as exc:
        raise JournalCorruptError(f"cannot load golden run {path}: {exc}") from exc
    if golden.events[-1].type not in TERMINAL:
        raise JournalCorruptError(f"golden run {path} has not finished")
    return golden


def _tool_calls(events: Sequence[Event]) -> list[tuple[int, str]]:
    return [
        (step.index, tool_key(step.request))
        for step in recorded_steps(events)
        if step.kind is StepKind.TOOL
    ]


def _contract_failures(events: Sequence[Event]) -> dict[tuple[str, str], tuple[int, str]]:
    failures: dict[tuple[str, str], tuple[int, str]] = {}
    for step in recorded_steps(events):
        if step.kind is StepKind.TOOL and step.outcome is not None:
            error_type = str(step.outcome.payload.get("error_type"))
            if error_type in CONTRACT_ERRORS:
                key = (tool_key(step.request), error_type)
                failures.setdefault(key, (step.index, str(step.outcome.payload["message"])))
    return failures


def compare(baseline: Sequence[Event], candidate: Sequence[Event]) -> list[Finding]:
    """Behavioural differences between two journals of the same task."""
    findings: list[Finding] = []

    known = _contract_failures(baseline)
    for key, (step, message) in _contract_failures(candidate).items():
        if key not in known:
            findings.append(
                Finding(kind=FindingKind.SCHEMA_MISMATCH, step=step, detail=message)
            )

    before, after = _tool_calls(baseline), _tool_calls(candidate)
    for position in range(max(len(before), len(after))):
        expected = before[position][1] if position < len(before) else "no further call"
        actual = after[position][1] if position < len(after) else "no further call"
        if expected != actual:
            findings.append(
                Finding(
                    kind=FindingKind.TOOL_SELECTION_DRIFT,
                    step=after[position][0] if position < len(after) else None,
                    detail=f"tool call {position}: baseline {expected}, candidate {actual}",
                )
            )
            break  # everything after the first difference is a consequence

    old_end, new_end = baseline[-1], candidate[-1]
    if new_end.type in TERMINAL:
        old_result = f"{old_end.type} {canonical_json(old_end.payload)}"
        new_result = f"{new_end.type} {canonical_json(new_end.payload)}"
        if old_result != new_result:
            findings.append(
                Finding(
                    kind=FindingKind.OUTPUT_REGRESSION,
                    step=None,
                    detail=f"baseline {old_result}, candidate {new_result}",
                )
            )
    return findings


def _contract_changes(recorded: JsonValue, agent: Agent) -> list[Finding]:
    """Schema changes, which also reveal ones a replay would not trip over."""
    old = {str(tool["name"]): tool for tool in _as_dicts(recorded)}
    new = {str(tool["name"]): tool for tool in _as_dicts(tool_contracts(agent))}
    findings = []
    for name, contract in old.items():
        if name not in new:
            problems = [f"tool {name} no longer exists"]
        else:
            problems = [
                f"{field} of {name} was {canonical_json(contract[field])} "
                f"now {canonical_json(new[name][field])}"
                for field in ("input_schema", "output_schema")
                if contract[field] != new[name][field]
            ]
        findings += [
            Finding(kind=FindingKind.SCHEMA_MISMATCH, step=None, detail=problem)
            for problem in problems
        ]
    return findings


def _as_dicts(value: JsonValue) -> list[dict[str, JsonValue]]:
    if not isinstance(value, list):
        raise JournalCorruptError("journal has malformed tool contracts")
    return [item for item in value if isinstance(item, dict)]


def _check_golden(
    golden: GoldenRun, agent: Agent, config: ModelConfig, model: Model | None, from_step: int
) -> list[Finding]:
    setup = current_setup(golden.events)
    findings = _contract_changes(setup["tools"], agent)
    with SqliteStore(":memory:") as store:
        # Imported as a root run: its parent, if any, is not in this store.
        root = golden.run.model_copy(update={"parent_run_id": None, "fork_step": None})
        store.create_run(root, golden.events)
        child = fork(
            store, agent, root.run_id, from_step=from_step, mode="offline", config=config
        )
        try:
            resume(store, agent, model or CassetteModel(golden.events, from_step=from_step), child)
        except CassetteMissError as exc:
            # The run stopped for lack of a recording, so comparing the rest of
            # it with the baseline would report differences that mean nothing.
            stale = Finding(kind=FindingKind.STALE_RECORDING, step=None, detail=str(exc))
            return [*findings, stale]
        except ReplayDivergenceError as exc:
            diverged = Finding(kind=FindingKind.REPLAY_DIVERGENCE, step=None, detail=str(exc))
            return [*findings, diverged]
        except LiveCallBlockedError as exc:
            blocked = Finding(kind=FindingKind.LIVE_CALL_BLOCKED, step=None, detail=str(exc))
            findings.append(blocked)
        except Exception:
            # Whatever ended the run is journaled as run_failed and compared
            # below. Anything that was not journaled is our problem: re-raise.
            if load_events(store, child)[-1].type is not EventType.RUN_FAILED:
                raise
        return findings + compare(golden.events, load_events(store, child))


def run_regression(
    goldens: Sequence[Path],
    agent: Agent,
    config: ModelConfig,
    model: Model | None = None,
    *,
    from_step: int = 0,
) -> Report:
    """Replay each golden run offline with the current agent and config.

    Without ``model``, completions come from each golden's own recording.
    """
    if not goldens:
        raise DurableFlowError("no golden runs to check; refusing to pass an empty suite")
    results = []
    for path in goldens:
        golden = load_golden(path)
        recorded = ModelConfig.model_validate(current_setup(golden.events)["config"])
        results.append(
            GoldenResult(
                golden=path.name,
                config_changed=recorded != config,
                findings=_check_golden(golden, agent, config, model, from_step),
            )
        )
    return Report(results=results)
