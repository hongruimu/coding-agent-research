import hashlib
import json
import sys
from pathlib import Path

from coding_agent.context import FileEvidence, InstructionCandidate
from coding_agent.eval_runner import run_evaluation
from coding_agent.evals.results import validate_run_record
from coding_agent.model import ModelResponse, ScriptedModel
from coding_agent.protocol import ResponseKind, ToolCall

TASK_ROOT = Path("evals/tasks/bug-fix-v1")
GRADER_ROOT = Path("evals/graders/bug-fix-v1")


def _fixing_model() -> ScriptedModel:
    pytest_argv = [sys.executable, "-m", "pytest", "-q"]
    return ScriptedModel(
        [
            ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="r1",
                        name="read",
                        arguments={"path": "src/text_tools/slug.py"},
                    ),
                ),
            ),
            ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="e1",
                        name="edit",
                        arguments={
                            "path": "src/text_tools/slug.py",
                            "old_string": 'return value.strip().lower().replace(" ", "-")',
                            "new_string": 'return "-".join(value.strip().lower().split())',
                        },
                    ),
                ),
            ),
            ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(id="run1", name="run", arguments={"argv": pytest_argv}),
                ),
            ),
            ModelResponse(kind=ResponseKind.FINAL, content="done"),
        ]
    )


def _run(tmp_path: Path, model: ScriptedModel):
    return run_evaluation(
        task_contract_path=TASK_ROOT / "task.json",
        grader_contract_path=GRADER_ROOT / "grader.json",
        tasks_root=Path("evals/tasks"),
        graders_root=Path("evals/graders"),
        model=model,
        run_root=tmp_path / "run",
        run_id="run-1",
        max_steps=12,
    )


def test_bug_fix_closed_loop_passes_independent_grader(tmp_path: Path) -> None:
    result = _run(tmp_path, _fixing_model())

    assert result.termination_reason == "completed"
    assert result.functional_passed is True
    assert result.grader_result["passed"] is True
    assert result.grader_result["changed_files"] == ["src/text_tools/slug.py"]

    # the independent grader judged exactly once and produced a full trajectory
    record = result.record
    validate_run_record(record)
    assert record["results"]["overall"] == "pass"
    assert [call["tool"] for call in record["tool_calls"]] == ["run"]
    assert record["termination"]["reason"] == "completed"


def test_missing_command_does_not_misalign_the_next_run_record(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="missing",
                        name="run",
                        arguments={"argv": ["definitely-not-a-real-command-xyz"]},
                    ),
                    ToolCall(
                        id="working",
                        name="run",
                        arguments={"argv": [sys.executable, "-c", "print('ok')"]},
                    ),
                ),
            ),
            ModelResponse(kind=ResponseKind.FINAL, content="done"),
        ]
    )

    result = _run(tmp_path, model)

    tool_calls = result.record["tool_calls"]
    assert [call["id"] for call in tool_calls] == ["missing", "working"]
    assert tool_calls[0]["exit_code"] == -1
    assert "FileNotFoundError" in tool_calls[0]["stderr"]["text"]
    assert tool_calls[1]["exit_code"] == 0
    assert tool_calls[1]["stdout"]["text"] == "ok\n"


def test_record_is_written_outside_the_agent_workspace(tmp_path: Path) -> None:
    _run(tmp_path, _fixing_model())

    run_root = tmp_path / "run"
    workspace = run_root / "workspace"
    record_path = run_root / "record.json"

    assert record_path.exists()
    assert not record_path.resolve().is_relative_to(workspace.resolve())

    document = json.loads(record_path.read_text(encoding="utf-8"))
    validate_run_record(document)


def test_eval_runner_accepts_explicit_context_candidates(tmp_path: Path) -> None:
    source_path = TASK_ROOT / "workspace" / "src" / "text_tools" / "slug.py"
    content = source_path.read_text(encoding="utf-8")
    model = ScriptedModel([ModelResponse(kind=ResponseKind.FINAL, content="done")])

    run_evaluation(
        task_contract_path=TASK_ROOT / "task.json",
        grader_contract_path=GRADER_ROOT / "grader.json",
        tasks_root=Path("evals/tasks"),
        graders_root=Path("evals/graders"),
        model=model,
        run_root=tmp_path / "run",
        run_id="context-run",
        max_steps=1,
        context_target_paths=("src/text_tools/slug.py",),
        instruction_candidates=(
            InstructionCandidate(
                id="project",
                source="AGENTS.md",
                scope=".",
                content="Keep changes inside the workspace.",
            ),
        ),
        file_evidence=(
            FileEvidence(
                id="slug",
                source="kickoff",
                path="src/text_tools/slug.py",
                content=content,
                sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            ),
        ),
    )

    (model_input,) = model.calls
    assert model_input[0].role.value == "system"
    assert "Keep changes inside the workspace." in model_input[0].content
    assert 'return value.strip().lower().replace(" ", "-")' in model_input[0].content
    assert model_input[1].role.value == "user"


def test_no_edit_fails_the_grader_and_the_overall_result(tmp_path: Path) -> None:
    model = ScriptedModel([ModelResponse(kind=ResponseKind.FINAL, content="done")])
    result = _run(tmp_path, model)

    assert result.functional_passed is False
    assert result.grader_result["passed"] is False
    assert "diff:empty" in result.grader_result["failure_reasons"]
    assert result.record["results"]["overall"] == "fail"
