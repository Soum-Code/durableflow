from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from pydantic import JsonValue

from durableflow import (
    Agent,
    Context,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    StepFailedError,
    cli,
    fork,
    open_store,
    resume,
    run_regression,
    start,
)
from durableflow.errors import DurableFlowError
from durableflow.regression import export_golden, load_golden

GOLDEN = Path(__file__).parent.parent / "regression" / "golden"
MODEL = "examples.support_agent:policy_model"


def regress(
    report: Path,
    *,
    agent: str = "examples.support_agent:AGENT",
    config: str = "examples.support_agent:CONFIG",
    model: str | None = MODEL,
    golden: Path = GOLDEN,
) -> tuple[int, set[str]]:
    argv = ["regress", "--agent", agent, "--config", config, "--golden", str(golden)]
    argv += ["--report", str(report)]
    code = cli.main(argv + (["--model", model] if model else []))
    if not report.exists():
        return code, set()
    results = json.loads(report.read_text(encoding="utf-8"))["results"]
    return code, {finding["kind"] for result in results for finding in result["findings"]}


@pytest.mark.parametrize("model", [MODEL, None])
def test_unchanged_agent_passes(tmp_path: Path, model: str | None) -> None:
    assert regress(tmp_path / "r.json", model=model) == (0, set())


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        (
            {"config": "examples.support_agent:WEAKENED_CONFIG"},
            {"tool_selection_drift", "output_regression"},
        ),
        ({"model": "tests.faults:always_refunds"}, {"tool_selection_drift", "output_regression"}),
        ({"model": "tests.faults:reworded_answer"}, {"output_regression"}),
        (
            {"agent": "tests.faults:RENAMED_INPUT_AGENT"},
            {"schema_mismatch", "output_regression"},
        ),
        (
            {"agent": "tests.faults:DROPPED_OUTPUT_AGENT"},
            {"schema_mismatch"},
        ),
    ],
)
def test_injected_faults_fail_the_gate(
    tmp_path: Path, fault: dict[str, str], expected: set[str]
) -> None:
    code, kinds = regress(tmp_path / "r.json", **fault)  # type: ignore[arg-type]
    assert (code, kinds) == (1, expected)


def test_harmless_prompt_edit(tmp_path: Path) -> None:
    config = "tests.faults:TYPO_FIXED_CONFIG"
    # A model that can judge the new prompt passes it; recordings cannot judge it.
    assert regress(tmp_path / "a.json", config=config) == (0, set())
    assert regress(tmp_path / "b.json", config=config, model=None) == (3, {"stale_recording"})


def test_recorded_model_failure_replays_as_the_same_failure(tmp_path: Path) -> None:
    def run(ctx: Context, _: JsonValue) -> JsonValue:
        try:
            return ctx.call_model([{"role": "user", "content": "hi"}]).text
        except StepFailedError as exc:
            return f"fallback after {exc.error_type}"

    def unavailable(_: ModelRequest) -> ModelResponse:
        raise TimeoutError("slow")

    agent, config = Agent("fallback", run), ModelConfig(model="m", system_prompt="")
    golden = tmp_path / "g.json"
    with open_store(":memory:") as store:
        live = start(store, agent, unavailable, config, None)
        golden.write_text(export_golden(store, live.run_id), encoding="utf-8")
    assert live.output == "fallback after TimeoutError"
    assert run_regression([golden], agent, config).status == "passed"


def test_golden_run_keeps_lone_surrogates(tmp_path: Path) -> None:
    agent = Agent("echo", lambda ctx, text: text)
    config = ModelConfig(model="m", system_prompt="")
    golden = tmp_path / "g.json"
    with open_store(":memory:") as store:
        live = start(store, agent, lambda _: ModelResponse(), config, "file-\udc80")
        golden.write_text(export_golden(store, live.run_id), encoding="utf-8")
    assert load_golden(golden).events[-1].payload == {"output": "file-\udc80"}
    assert run_regression([golden], agent, config).status == "passed"


def test_unimportable_agent_is_an_error_not_a_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "broken_agent.py").write_text("def (", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert regress(tmp_path / "r.json", agent="broken_agent:AGENT") == (2, set())


def test_code_that_exits_cannot_pass_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "exiting_agent.py").write_text("import sys; sys.exit(0)", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert regress(tmp_path / "r.json", agent="exiting_agent:AGENT") == (2, set())


def test_run_that_changed_prompt_midway_cannot_be_a_golden(tmp_path: Path) -> None:
    from examples.support_agent import AGENT, CONFIG, TICKETS, WEAKENED_CONFIG, policy_model

    with open_store(":memory:") as store:
        live = start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"])
        for step, exportable in ((0, True), (3, False)):
            child = fork(
                store, AGENT, live.run_id, from_step=step, mode="live", config=WEAKENED_CONFIG
            )
            resume(store, AGENT, policy_model, child)
            if exportable:
                assert export_golden(store, child)
            else:
                with pytest.raises(DurableFlowError, match="more than one"):
                    export_golden(store, child)


def test_unprintable_file_name_does_not_fail_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = tmp_path / "suite"
    suite.mkdir()
    golden = (GOLDEN / "refundable.json").read_text(encoding="utf-8")
    (suite / "払い戻し.json").write_text(golden, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    assert regress(tmp_path / "r.json", golden=suite) == (0, set())


def test_empty_suite_and_edited_golden_are_errors(tmp_path: Path) -> None:
    assert regress(tmp_path / "r.json", golden=tmp_path) == (2, set())
    suite = tmp_path / "suite"
    suite.mkdir()
    edited = (GOLDEN / "refundable.json").read_text(encoding="utf-8").replace("4200", "4300")
    (suite / "edited.json").write_text(edited, encoding="utf-8")
    assert regress(tmp_path / "r.json", golden=suite) == (2, set())


def test_export_show_replay_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from examples.support_agent import AGENT, CONFIG, TICKETS, policy_model

    db, out = str(tmp_path / "j.db"), tmp_path / "golden.json"
    with open_store(db) as store:
        start(store, AGENT, policy_model, CONFIG, TICKETS["refundable"], run_id="r")
    assert cli.main(["export", "r", "--store", db, "--out", str(out)]) == 0
    assert load_golden(out).run.run_id == "r"
    assert cli.main(["show", "r", "--store", db]) == 0
    agent = "examples.support_agent:AGENT"
    assert cli.main(["replay", "r", "--store", db, "--agent", agent, "--from-step", "3"]) == 0
    assert cli.main(["runs", "--store", db]) == 0
    printed = capsys.readouterr().out
    assert "run_completed" in printed and "fork of r at step 3" in printed
    assert cli.main(["show", "missing", "--store", db]) == 2
    assert cli.main(["replay", "r", "--store", db, "--agent", "nope:X"]) == 2
