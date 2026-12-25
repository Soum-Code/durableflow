"""Measure step-write and step-resume latency and write a JSON artifact.

step_write   One tool step through the public API: two durable commits (the
             call, then its outcome) plus validation and hashing. The tool
             itself does nothing.
step_resume  From calling resume() to the agent reaching its first unrecorded
             step: read the journal, verify the hash chain, re-execute.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
import statistics
import sys
import tempfile
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from pydantic import BaseModel, JsonValue

from durableflow import (
    Agent,
    Context,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    PostgresStore,
    SqlStore,
    Tool,
    open_store,
    resume,
    start,
)

WARMUP = 50
PAYLOAD = "x" * 256
CONFIG = ModelConfig(model="none", system_prompt="")


class Blob(BaseModel):
    index: int
    data: str


class Reached(BaseException):
    """Stops a run without finishing it, as a crash would."""


def no_model(_: ModelRequest) -> ModelResponse:
    raise AssertionError("benchmarks never call a model")


def percentiles(samples_ns: list[int]) -> dict[str, float | int]:
    cuts = statistics.quantiles(samples_ns, n=100, method="inclusive")
    result: dict[str, float | int] = {"samples": len(samples_ns)}
    for name, value in (("p50", cuts[49]), ("p95", cuts[94]), ("p99", cuts[98])):
        result[f"{name}_ms"] = round(value / 1e6, 4)
    result["max_ms"] = round(max(samples_ns) / 1e6, 4)
    return result


def make_agent(steps: int, marks: list[int], per_step: list[int] | None = None) -> Agent:
    def run(ctx: Context, _: JsonValue) -> JsonValue:
        for index in range(steps):
            began = perf_counter_ns()
            ctx.call_tool("echo", {"index": index, "data": PAYLOAD})
            if per_step is not None:
                per_step.append(perf_counter_ns() - began)
        marks.append(perf_counter_ns())
        raise Reached

    return Agent("benchmark", run, (Tool("echo", "", Blob, Blob, lambda blob: blob),))


def record(store: SqlStore, agent: Agent) -> str:
    run_id = f"bench-{uuid.uuid4().hex}"
    try:
        start(store, agent, no_model, CONFIG, None, run_id=run_id)
    except Reached:
        return run_id
    raise AssertionError("benchmark run was expected to stop early")


def measure_write(store: SqlStore, samples: int) -> dict[str, float | int]:
    durations: list[int] = []
    record(store, make_agent(samples + WARMUP, [], durations))
    return percentiles(durations[WARMUP:])


def measure_resume(store: SqlStore, steps: int, samples: int) -> dict[str, float | int]:
    marks: list[int] = []
    agent = make_agent(steps, marks)
    run_id = record(store, agent)
    durations: list[int] = []
    for _ in range(samples + WARMUP):
        began = perf_counter_ns()
        try:
            resume(store, agent, no_model, run_id)
        except Reached:
            durations.append(marks[-1] - began)
    return percentiles(durations[WARMUP:])


def describe(store: SqlStore) -> dict[str, str]:
    if isinstance(store, PostgresStore):
        connection = store._connection
        return {
            "backend": "postgresql",
            "version": connection.execute("SHOW server_version").fetchone()[0],
            "synchronous_commit": connection.execute("SHOW synchronous_commit").fetchone()[0],
        }
    return {
        "backend": "sqlite",
        "version": sqlite3.sqlite_version,
        "journal_mode": "WAL",
        "synchronous": "FULL",
    }


def benchmark(target: str, args: argparse.Namespace) -> dict[str, Any]:
    with open_store(target) as store:
        entry: dict[str, Any] = describe(store)
        print(f"measuring {entry['backend']} ...", flush=True)
        entry["step_write"] = measure_write(store, args.write_samples)
        entry["step_resume"] = {
            f"{steps}_steps": measure_resume(store, steps, args.resume_samples)
            for steps in args.history
        }
        return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postgres", help="also measure this disposable PostgreSQL database")
    parser.add_argument("--write-samples", type=int, default=2000)
    parser.add_argument("--resume-samples", type=int, default=500)
    parser.add_argument("--history", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/latency.json"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as directory:
        targets = [str(Path(directory) / "bench.db")]
        if args.postgres:
            targets.append(args.postgres)
        results = [benchmark(target, args) for target in targets]

    artifact = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": "python benchmarks/latency.py" + (" --postgres <url>" if args.postgres else ""),
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "durableflow": version("durableflow"),
            "pydantic": version("pydantic"),
        },
        "parameters": {
            "write_samples": args.write_samples,
            "resume_samples": args.resume_samples,
            "warmup_discarded": WARMUP,
            "tool_payload_bytes": len(PAYLOAD),
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
