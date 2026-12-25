"""Every exception DurableFlow raises on purpose."""

from __future__ import annotations


class DurableFlowError(Exception):
    """Base class for all DurableFlow errors."""


class StoreError(DurableFlowError):
    """The database rejected or failed an operation."""


class ConcurrentWriteError(StoreError):
    """Another writer already holds this run id or sequence number."""


class RunNotFoundError(DurableFlowError):
    """No run with the requested id exists in the store."""


class JournalCorruptError(DurableFlowError):
    """A journal failed hash-chain or structural verification."""


class RunFinishedError(DurableFlowError):
    """The run already completed or failed; fork it instead of resuming it."""


class InvalidForkError(DurableFlowError):
    """The requested fork point does not exist."""


class ReplayDivergenceError(DurableFlowError):
    """The agent did something different from what its journal recorded."""


class IndeterminateStepError(DurableFlowError):
    """A tool call was started but its outcome was never recorded."""


class FrozenMissError(DurableFlowError):
    """Offline replay asked for a tool response that was never recorded."""


class CassetteMissError(DurableFlowError):
    """Offline replay asked for a model completion that was never recorded."""


class LiveCallBlockedError(DurableFlowError):
    """Offline replay tried to open a connection to an external host."""


class StepFailedError(DurableFlowError):
    """A model or tool step failed. Agents may catch this and carry on.

    Live execution and replay raise it with identical attributes, so error
    handling inside an agent is as deterministic as its happy path.
    """

    def __init__(self, step: int, kind: str, error_type: str, message: str) -> None:
        super().__init__(f"{kind} step {step} failed: {error_type}: {message}")
        self.step = step
        self.kind = kind
        self.error_type = error_type
        self.message = message
