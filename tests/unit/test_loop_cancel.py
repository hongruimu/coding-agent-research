import os
import sys
import threading
import time
from pathlib import Path

import pytest

from coding_agent.exec import CommandLog, register_run_tools
from coding_agent.loop import TaskCancelledError, run
from coding_agent.model import ModelResponse, ScriptedModel
from coding_agent.protocol import Message, MessageRole, ResponseKind, ToolCall
from coding_agent.tools import ToolRegistry


def _assert_process_gone(pid: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    pytest.fail(f"process {pid} still present after process-group kill")


def test_task_cancelled_error_is_a_runtime_error() -> None:
    assert issubclass(TaskCancelledError, RuntimeError)


def test_cancel_before_model_call_raises_without_calling_model() -> None:
    cancel = threading.Event()
    cancel.set()
    model = ScriptedModel([ModelResponse(kind=ResponseKind.FINAL, content="done")])
    registry = ToolRegistry()

    with pytest.raises(TaskCancelledError):
        run(
            model,
            registry,
            [Message(role=MessageRole.USER, content="go")],
            max_steps=5,
            cancel=cancel,
        )

    assert model.calls == ()


def test_cancel_between_tool_results_stops_loop() -> None:
    cancel = threading.Event()
    executed: list[str] = []

    def make_tool(name: str):
        def tool() -> str:
            executed.append(name)
            if name == "cancel_me":
                cancel.set()
            return name

        return tool

    registry = ToolRegistry()
    registry.register("cancel_me", make_tool("cancel_me"))
    registry.register("never", make_tool("never"))

    model = ScriptedModel(
        [
            ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(id="c1", name="cancel_me", arguments={}),
                    ToolCall(id="c2", name="never", arguments={}),
                ),
            )
        ]
    )

    with pytest.raises(TaskCancelledError):
        run(
            model,
            registry,
            [Message(role=MessageRole.USER, content="go")],
            max_steps=5,
            cancel=cancel,
        )

    assert executed == ["cancel_me"]


def test_cancel_during_model_response_skips_first_tool() -> None:
    cancel = threading.Event()
    executed: list[str] = []

    class CancellingModel:
        def respond(self, messages) -> ModelResponse:
            cancel.set()
            return ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(id="c1", name="record", arguments={"value": "x"}),
                ),
            )

    registry = ToolRegistry()

    def record(value: str) -> str:
        executed.append(value)
        return value

    registry.register("record", record)

    with pytest.raises(TaskCancelledError):
        run(
            CancellingModel(),
            registry,
            [Message(role=MessageRole.USER, content="go")],
            max_steps=5,
            cancel=cancel,
        )

    assert executed == []


def test_cancel_during_command_kills_process_group_and_stops_loop(
    tmp_path: Path,
) -> None:
    cancel = threading.Event()
    registry = ToolRegistry()
    log = CommandLog()
    register_run_tools(registry, tmp_path, command_log=log, cancel=cancel)

    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(30)\n"
    )

    model = ScriptedModel(
        [
            ModelResponse(
                kind=ResponseKind.TOOL_CALLS,
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="run",
                        arguments={"argv": [sys.executable, "-c", script]},
                    ),
                ),
            )
        ]
    )

    def _cancel_soon() -> None:
        time.sleep(0.5)
        cancel.set()

    thread = threading.Thread(target=_cancel_soon, daemon=True)
    thread.start()

    with pytest.raises(TaskCancelledError):
        run(
            model,
            registry,
            [Message(role=MessageRole.USER, content="go")],
            max_steps=5,
            cancel=cancel,
        )
    thread.join(timeout=5)

    (outcome,) = list(log)
    assert outcome.cancelled is True
    assert outcome.exit_code is None

    child_pid = int(pid_file.read_text())
    _assert_process_gone(child_pid)


def test_cancel_none_preserves_existing_behavior() -> None:
    model = ScriptedModel([ModelResponse(kind=ResponseKind.FINAL, content="done")])
    registry = ToolRegistry()

    result = run(
        model,
        registry,
        [Message(role=MessageRole.USER, content="go")],
        max_steps=5,
    )

    assert result.final_text == "done"
    assert result.stop_reason.value == "final"
