"""Command line interface: ``durableflow runs|show|replay|export|regress``."""

from __future__ import annotations

import argparse
import importlib
import io
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from durableflow.agent import Agent, ModelConfig
from durableflow.engine import load_events, replay
from durableflow.errors import DurableFlowError
from durableflow.events import canonical_json
from durableflow.regression import CassetteModel, export_golden, run_regression
from durableflow.store import open_store

EXIT_CODES = {"passed": 0, "regressed": 1, "stale": 3}
EXIT_ERROR = 2


def _load(reference: str) -> Any:
    """Import ``package.module:ATTRIBUTE`` from the current directory."""
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise DurableFlowError(f"expected module:attribute, got {reference!r}")
    if (cwd := str(Path.cwd())) not in sys.path:
        sys.path.insert(0, cwd)
    try:
        return getattr(importlib.import_module(module_name), attribute)
    except Exception as exc:  # user code can fail to import in any way
        raise DurableFlowError(
            f"cannot load {reference!r}: {type(exc).__name__}: {exc}"
        ) from exc


def _load_agent(reference: str) -> Agent:
    agent = _load(reference)
    if not isinstance(agent, Agent):
        raise DurableFlowError(f"{reference!r} is not a durableflow.Agent")
    return agent


def _load_config(reference: str) -> ModelConfig:
    config = _load(reference)
    if not isinstance(config, ModelConfig):
        raise DurableFlowError(f"{reference!r} is not a durableflow.ModelConfig")
    return config


def _load_model(reference: str) -> Any:
    model = _load(reference)
    if not callable(model):
        raise DurableFlowError(f"{reference!r} is not callable")
    return model


def _runs(args: argparse.Namespace) -> int:
    with open_store(args.store) as store:
        for run in store.list_runs():
            origin = f"fork of {run.parent_run_id} at step {run.fork_step}"
            print(run.run_id, run.agent, run.created_at, origin if run.parent_run_id else "root")
    return 0


def _show(args: argparse.Namespace) -> int:
    with open_store(args.store) as store:
        for event in load_events(store, args.run_id):
            step = "-" if event.step is None else event.step
            print(f"{event.seq:>4} {step:>4} {event.type:<16} {canonical_json(event.payload)}")
    return 0


def _replay(args: argparse.Namespace) -> int:
    agent = _load_agent(args.agent)
    config = _load_config(args.config) if args.config else None
    with open_store(args.store) as store:
        model = (
            _load_model(args.model)
            if args.model
            else CassetteModel(load_events(store, args.run_id), from_step=args.from_step)
        )
        result = replay(
            store, agent, model, args.run_id, from_step=args.from_step, config=config
        )
    print(f"run {result.run_id}: {result.steps} steps, {result.replayed_steps} from the journal")
    print(canonical_json(result.output))
    return 0


def _export(args: argparse.Namespace) -> int:
    with open_store(args.store) as store:
        Path(args.out).write_text(
            export_golden(store, args.run_id), encoding="utf-8", newline="\n"
        )
    print(f"wrote {args.out}; review it for secrets before committing")
    return 0


def _regress(args: argparse.Namespace) -> int:
    report = run_regression(
        sorted(Path(args.golden).glob("*.json")),
        _load_agent(args.agent),
        _load_config(args.config),
        _load_model(args.model) if args.model else None,
        from_step=args.from_step,
    )
    if args.report:
        Path(args.report).write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    for result in report.results:
        print(f"{'FAIL' if result.findings else 'ok':<4} {result.golden}")
        for finding in result.findings:
            print(f"     {finding.kind} (step {finding.step}): {ascii(finding.detail)[1:-1]}")
    print(f"{report.status}: {len(report.results)} golden runs checked")
    return EXIT_CODES[report.status]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="durableflow", description=__doc__)
    commands = parser.add_subparsers(required=True)

    stored = argparse.ArgumentParser(add_help=False)
    stored.add_argument(
        "--store", default="durableflow.db", help="SQLite path or postgresql:// URL"
    )
    code = argparse.ArgumentParser(add_help=False)
    code.add_argument("--agent", required=True, help="module:ATTRIBUTE of an Agent")
    code.add_argument("--model", help="module:ATTRIBUTE of a model; default: recorded completions")
    code.add_argument("--from-step", type=int, default=0, help="keep this many recorded steps")

    runs = commands.add_parser("runs", parents=[stored], help="list runs")
    runs.set_defaults(handler=_runs)

    show = commands.add_parser("show", parents=[stored], help="verify and print a journal")
    show.add_argument("run_id")
    show.set_defaults(handler=_show)

    rerun = commands.add_parser("replay", parents=[stored, code], help="fork and finish offline")
    rerun.add_argument("run_id")
    rerun.add_argument("--config", help="module:ATTRIBUTE of a ModelConfig; default: recorded")
    rerun.set_defaults(handler=_replay)

    export = commands.add_parser("export", parents=[stored], help="save a run as a golden file")
    export.add_argument("run_id")
    export.add_argument("--out", required=True)
    export.set_defaults(handler=_export)

    regress = commands.add_parser(
        "regress",
        parents=[code],
        help="check golden runs offline",
        epilog="exit codes: 0 passed, 1 regressed, 2 error, 3 recordings are stale",
    )
    regress.add_argument("--config", required=True, help="module:ATTRIBUTE of a ModelConfig")
    regress.add_argument("--golden", required=True, help="directory of golden run files")
    regress.add_argument("--report", help="write findings to this JSON file")
    regress.set_defaults(handler=_regress)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A piped Windows console cannot encode every file name or agent name.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        return int(args.handler(args))
    except SystemExit as exc:  # from user code; its exit code is not a verdict
        print(f"error: the code under test exited (code {exc.code})", file=sys.stderr)
        return EXIT_ERROR
    except (DurableFlowError, OSError) as exc:
        print(f"error: {ascii(str(exc))[1:-1]}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
