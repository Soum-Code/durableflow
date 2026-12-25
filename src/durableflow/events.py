"""The journal's data model: events, hash chain, and folds over an event list."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from durableflow.errors import JournalCorruptError

GENESIS_HASH = "0" * 64

Payload = dict[str, JsonValue]


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    RUN_FORKED = "run_forked"
    MODEL_CALLED = "model_called"
    MODEL_RESPONDED = "model_responded"
    MODEL_FAILED = "model_failed"
    TOOL_CALLED = "tool_called"
    TOOL_RESPONDED = "tool_responded"
    TOOL_FAILED = "tool_failed"
    STATE_CHANGED = "state_changed"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"


class StepKind(StrEnum):
    MODEL = "model"
    TOOL = "tool"
    STATE = "state"


TERMINAL = frozenset({EventType.RUN_COMPLETED, EventType.RUN_FAILED})
_OPENS_STEP = {
    EventType.MODEL_CALLED: StepKind.MODEL,
    EventType.TOOL_CALLED: StepKind.TOOL,
    EventType.STATE_CHANGED: StepKind.STATE,
}
_CLOSES_STEP = {
    EventType.MODEL_RESPONDED: StepKind.MODEL,
    EventType.MODEL_FAILED: StepKind.MODEL,
    EventType.TOOL_RESPONDED: StepKind.TOOL,
    EventType.TOOL_FAILED: StepKind.TOOL,
}


def canonical_json(value: object) -> str:
    """Serialise to one byte-stable form. Raises on NaN and non-JSON types."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalise(value: object) -> Any:
    """Round-trip through JSON so live values equal what replay will return."""
    return json.loads(canonical_json(value))


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    agent: str
    parent_run_id: str | None = None
    fork_step: int | None = None
    created_at: str


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    step: int | None
    type: EventType
    payload: Payload
    created_at: str
    prev_hash: str
    hash: str

    def expected_hash(self) -> str:
        # run_id is deliberately not hashed: a fork's copied prefix keeps the
        # parent's hashes, which is what makes prefix identity checkable.
        body = canonical_json(
            [self.seq, self.step, self.type.value, self.payload, self.created_at]
        )
        return hashlib.sha256(f"{self.prev_hash}\n{body}".encode()).hexdigest()


def next_event(
    previous: Event | None, type_: EventType, payload: Payload, step: int | None = None
) -> Event:
    """Build the event that follows ``previous`` in the hash chain."""
    draft = Event(
        seq=0 if previous is None else previous.seq + 1,
        step=step,
        type=type_,
        payload=payload,
        created_at=utc_now(),
        prev_hash=GENESIS_HASH if previous is None else previous.hash,
        hash="",
    )
    return draft.model_copy(update={"hash": draft.expected_hash()})


@dataclass(frozen=True)
class RecordedStep:
    index: int
    kind: StepKind
    request: Payload
    outcome: Event | None
    """``None`` when the process died between the call and its outcome."""


def recorded_steps(events: Sequence[Event]) -> list[RecordedStep]:
    """Group events into steps, rejecting any structurally impossible journal."""
    steps: list[RecordedStep] = []
    for event in events:
        if (kind := _OPENS_STEP.get(event.type)) is not None:
            if event.step != len(steps) or (steps and steps[-1].outcome is None):
                raise JournalCorruptError(f"event {event.seq} opens step {event.step} out of order")
            outcome = event if kind is StepKind.STATE else None
            steps.append(RecordedStep(len(steps), kind, event.payload, outcome))
        elif (kind := _CLOSES_STEP.get(event.type)) is not None:
            last = steps[-1] if steps else None
            if last is None or last.outcome or last.kind != kind or last.index != event.step:
                raise JournalCorruptError(f"event {event.seq} closes a step that is not open")
            steps[-1] = RecordedStep(last.index, last.kind, last.request, event)
    return steps


def verify_chain(events: Sequence[Event]) -> None:
    """Raise :class:`JournalCorruptError` unless the journal is intact."""
    if not events or events[0].type is not EventType.RUN_STARTED:
        raise JournalCorruptError("journal does not begin with run_started")
    previous_hash = GENESIS_HASH
    for position, event in enumerate(events):
        if event.seq != position:
            raise JournalCorruptError(f"expected seq {position}, found {event.seq}")
        if event.prev_hash != previous_hash or event.hash != event.expected_hash():
            raise JournalCorruptError(f"hash chain broken at seq {event.seq}")
        if event.type in TERMINAL and position != len(events) - 1:
            raise JournalCorruptError(f"events recorded after {event.type} at seq {event.seq}")
        previous_hash = event.hash
