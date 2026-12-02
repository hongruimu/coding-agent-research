import json
from datetime import datetime, timezone

import pytest

from coding_agent.evals.results import (
    FunctionalStatus,
    validate_run_record,
)
from coding_agent.exec import CommandOutcome
from coding_agent.protocol import Message, MessageRole, ToolCall, ToolResult
from coding_agent.trajectory import (
    BudgetSpec,
    RunMetadata,
    build_run_record,
    serialize_run_record,
)


def _metadata() -> RunMetadata:
    return RunMetadata(
        run_id="run-1",
        task_id="bug-fix-v1",
        task_version="1.0.0",
        grader_id="bug-fix-v1",
        grader_version="1.0.0",
        code_revision="abc123",
        working_tree="clean",
        model_provider=None,
        model_name="scripted",
        started_at=datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc),
        finished_at=datetime(2026, 11, 26, 0, 0, 1, 250000, tzinfo=timezone.utc),
        environment={"python": "3.13", "network": "disabled"},
    )


def _budgets() -> dict[str, BudgetSpec]:
    return {
        "steps": BudgetSpec(limit=10, observed=2, source="runner"),
        "time_seconds": BudgetSpec(limit=60, observed=1.25, source="monotonic_clock"),
        "tool_calls": BudgetSpec(limit=20, observed=1, source="runner"),
        "output_bytes": BudgetSpec(limit=4096, observed=7, source="recorder"),
        "cost_usd": BudgetSpec(limit=None, observed=None, source=None),
    }


def _outcome(
    *,
    argv: tuple[str, ...] = ("python", "-c", "print('hello')"),
    exit_code: int | None = 0,
    stdout: str = "hello\n",
    stderr: str = "",
    start_error: str | None = None,
) -> CommandOutcome:
    return CommandOutcome(
        argv=argv,
        cwd=None,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=False,
        stderr_truncated=False,
        stdout_input_bytes=len(stdout.encode("utf-8")),
        stderr_input_bytes=len(stderr.encode("utf-8")),
        timed_out=False,
        duration_ms=12,
        start_error=start_error,
    )


def _history(argv: list[str] | None = None) -> list[Message]:
    argv = argv or ["python", "-c", "print('hello')"]
    return [
        Message(role=MessageRole.USER, content="run the tests"),
        Message(
            role=MessageRole.ASSISTANT,
            tool_calls=(ToolCall(id="c1", name="run", arguments={"argv": argv}),),
        ),
        Message(
            role=MessageRole.TOOL,
            tool_result=ToolResult(
                tool_call_id="c1",
                content="exit_code: 0\nstdout:\nhello\n\nstderr:\n\n",
                is_error=False,
            ),
        ),
        Message(role=MessageRole.ASSISTANT, content="done"),
    ]


def test_builds_a_valid_run_record_for_a_completed_run() -> None:
    record = build_run_record(
        _history(),
        [_outcome()],
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason="completed",
        duration_ms=1250,
    )

    validate_run_record(record)  # does not raise
    assert record["schema"] == "coding-agent/eval-run-record-v1"
    assert record["termination"]["reason"] == "completed"
    assert [m["role"] for m in record["messages"]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    (tool_call,) = record["tool_calls"]
    assert tool_call["tool"] == "run"
    assert tool_call["exit_code"] == 0
    assert tool_call["stdout"]["text"] == "hello\n"
    assert record["results"]["overall"] == "pass"


def test_tool_calls_correlate_with_command_outcomes_in_order() -> None:
    messages = [
        Message(role=MessageRole.USER, content="run two commands"),
        Message(
            role=MessageRole.ASSISTANT,
            tool_calls=(
                ToolCall(id="c1", name="run", arguments={"argv": ["echo", "a"]}),
                ToolCall(id="c2", name="run", arguments={"argv": ["echo", "b"]}),
            ),
        ),
        Message(
            role=MessageRole.TOOL,
            tool_result=ToolResult(tool_call_id="c1", content="a", is_error=False),
        ),
        Message(
            role=MessageRole.TOOL,
            tool_result=ToolResult(tool_call_id="c2", content="b", is_error=False),
        ),
        Message(role=MessageRole.ASSISTANT, content="done"),
    ]
    outcomes = [
        _outcome(argv=("echo", "a"), stdout="a\n"),
        _outcome(argv=("echo", "b"), stdout="b\n"),
    ]

    record = build_run_record(
        messages,
        outcomes,
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason="completed",
        duration_ms=1250,
    )

    tool_calls = record["tool_calls"]
    assert [call["id"] for call in tool_calls] == ["c1", "c2"]
    assert tool_calls[0]["stdout"]["text"] == "a\n"
    assert tool_calls[1]["stdout"]["text"] == "b\n"


def test_start_failure_keeps_later_run_outcomes_aligned() -> None:
    messages = [
        Message(role=MessageRole.USER, content="run two commands"),
        Message(
            role=MessageRole.ASSISTANT,
            tool_calls=(
                ToolCall(id="c1", name="run", arguments={"argv": ["missing"]}),
                ToolCall(id="c2", name="run", arguments={"argv": ["echo", "ok"]}),
            ),
        ),
        Message(
            role=MessageRole.TOOL,
            tool_result=ToolResult(
                tool_call_id="c1",
                content="FileNotFoundError: missing",
                is_error=True,
            ),
        ),
        Message(
            role=MessageRole.TOOL,
            tool_result=ToolResult(tool_call_id="c2", content="ok", is_error=False),
        ),
        Message(role=MessageRole.ASSISTANT, content="done"),
    ]
    outcomes = [
        _outcome(
            argv=("missing",),
            exit_code=None,
            stdout="",
            stderr="",
            start_error="FileNotFoundError: missing",
        ),
        _outcome(argv=("echo", "ok"), stdout="ok\n"),
    ]

    record = build_run_record(
        messages,
        outcomes,
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason="completed",
        duration_ms=1250,
    )

    tool_calls = record["tool_calls"]
    assert [call["id"] for call in tool_calls] == ["c1", "c2"]
    assert tool_calls[0]["exit_code"] == -1
    assert tool_calls[0]["stderr"]["text"] == "FileNotFoundError: missing"
    assert tool_calls[1]["exit_code"] == 0
    assert tool_calls[1]["stdout"]["text"] == "ok\n"


def test_redacts_secrets_in_command_arguments_and_output() -> None:
    secret = "supersecret123"
    outcome = _outcome(
        argv=("echo", secret),
        stdout=f"token={secret}\n",
    )
    messages = _history(["echo", secret])

    record = build_run_record(
        messages,
        [outcome],
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason="completed",
        duration_ms=1250,
        secrets={"api_token": secret},
    )

    stdout_text = record["tool_calls"][0]["stdout"]["text"]
    arguments_text = record["tool_calls"][0]["arguments"]["text"]
    assert secret not in stdout_text
    assert secret not in arguments_text
    assert "[REDACTED:api_token]" in stdout_text
    assert "[REDACTED:api_token]" in arguments_text


def test_truncates_long_output_with_metadata() -> None:
    outcome = _outcome(
        argv=("cat",),
        stdout="A" * 100000,
    )
    record = build_run_record(
        _history(["cat"]),
        [outcome],
        metadata=_metadata(),
        retention_max_output_bytes=1000,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason="completed",
        duration_ms=1250,
    )

    stdout = record["tool_calls"][0]["stdout"]
    assert stdout["truncated"] is True
    assert stdout["stored_bytes"] <= 1000
    assert len(stdout["text"].encode("utf-8")) <= 1000


@pytest.mark.parametrize(
    "reason",
    ["completed", "step_limit_exceeded", "cancelled", "protocol_error"],
)
def test_termination_reason_four_values(reason: str) -> None:
    record = build_run_record(
        _history(),
        [_outcome()],
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason=reason,
        duration_ms=1250,
    )

    validate_run_record(record)
    assert record["termination"]["reason"] == reason


def test_functional_failure_produces_overall_fail() -> None:
    record = build_run_record(
        _history(),
        [_outcome(exit_code=1, stdout="FAILED\n")],
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        functional=FunctionalStatus.FAIL,
        termination_reason="completed",
        duration_ms=1250,
    )

    assert record["results"]["functional"] == "fail"
    assert record["results"]["overall"] == "fail"
    assert "functional:fail" in record["results"]["failure_reasons"]


def test_serialized_record_round_trips_and_validates() -> None:
    record = build_run_record(
        _history(),
        [_outcome()],
        metadata=_metadata(),
        retention_max_output_bytes=1024,
        retention_max_record_bytes=65536,
        budgets=_budgets(),
        termination_reason="completed",
        duration_ms=1250,
    )

    serialized = serialize_run_record(record)
    reparsed = json.loads(serialized)

    validate_run_record(reparsed)
    assert reparsed["run"]["id"] == "run-1"
