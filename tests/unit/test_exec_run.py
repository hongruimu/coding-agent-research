import os
import sys
import time
from pathlib import Path

import pytest

from coding_agent.exec import CommandArgumentError, CommandLog, register_run_tools
from coding_agent.files import PathEscapesRootError
from coding_agent.protocol import ToolCall, ToolResultStatus
from coding_agent.tools import ToolParameterError, ToolRegistry


def _registry(tmp_path: Path, **kwargs) -> tuple[ToolRegistry, CommandLog]:
    registry = ToolRegistry()
    log = CommandLog()
    register_run_tools(registry, tmp_path, command_log=log, **kwargs)
    return registry, log


def _call(
    argv: list[str],
    cwd: str | None = None,
    timeout_seconds: float | None = None,
) -> ToolCall:
    arguments: dict[str, object] = {"argv": argv}
    if cwd is not None:
        arguments["cwd"] = cwd
    if timeout_seconds is not None:
        arguments["timeout_seconds"] = timeout_seconds
    return ToolCall(id="call-1", name="run", arguments=arguments)


def _assert_process_gone(pid: int, *, timeout: float = 5.0) -> None:
    """Require *pid* to be reaped (not running, not a lingering zombie)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    pytest.fail(f"process {pid} still present after process-group kill")


def test_run_returns_exit_code_stdout_and_stderr(tmp_path: Path) -> None:
    registry, log = _registry(tmp_path)

    result = registry.execute(
        _call(
            [
                sys.executable,
                "-c",
                "import sys; print('hello'); print('err', file=sys.stderr)",
            ]
        )
    )

    assert result.is_error is False
    assert "exit_code: 0" in result.content
    assert "hello" in result.content
    assert "err" in result.content

    (outcome,) = list(log)
    assert outcome.exit_code == 0
    assert outcome.timed_out is False


def test_run_nonzero_exit_is_a_normal_result(tmp_path: Path) -> None:
    registry, log = _registry(tmp_path)

    result = registry.execute(_call([sys.executable, "-c", "import sys; sys.exit(3)"]))

    assert result.is_error is False
    assert "exit_code: 3" in result.content

    (outcome,) = list(log)
    assert outcome.exit_code == 3
    assert outcome.timed_out is False


def test_run_truncates_stdout_with_marker(tmp_path: Path) -> None:
    registry, log = _registry(tmp_path, max_output_bytes=1000)

    result = registry.execute(
        _call([sys.executable, "-c", "import sys; sys.stdout.write('A' * 100000)"])
    )

    assert result.is_error is False
    assert result.status is ToolResultStatus.TRUNCATED
    assert "[truncated: stdout stored 1000 of 100000 bytes]" in result.content

    (outcome,) = list(log)
    assert outcome.stdout_truncated is True
    assert outcome.stdout_input_bytes == 100000
    assert len(outcome.stdout.encode("utf-8")) == 1000


def test_run_truncates_stderr_with_marker(tmp_path: Path) -> None:
    registry, log = _registry(tmp_path, max_output_bytes=1000)

    result = registry.execute(
        _call([sys.executable, "-c", "import sys; sys.stderr.write('B' * 100000)"])
    )

    assert result.is_error is False
    assert result.status is ToolResultStatus.TRUNCATED
    assert "[truncated: stderr stored 1000 of 100000 bytes]" in result.content

    (outcome,) = list(log)
    assert outcome.stderr_truncated is True
    assert outcome.stderr_input_bytes == 100000


def test_run_timeout_is_an_error_result_and_kills_the_process_group(
    tmp_path: Path,
) -> None:
    registry, log = _registry(tmp_path)
    pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(30)\n"
    )

    result = registry.execute(
        _call([sys.executable, "-c", script], timeout_seconds=0.5)
    )

    assert result.is_error is True
    assert "CommandTimeoutError" in result.content

    (outcome,) = list(log)
    assert outcome.timed_out is True
    assert outcome.exit_code is None

    child_pid = int(pid_file.read_text())
    _assert_process_gone(child_pid)


def test_run_missing_command_is_an_error_result(tmp_path: Path) -> None:
    registry, log = _registry(tmp_path)

    result = registry.execute(_call(["definitely-not-a-real-command-xyz"]))

    assert result.is_error is True
    assert "CommandStartError" in result.content
    assert "FileNotFoundError" in result.content

    (outcome,) = list(log)
    assert outcome.argv == ("definitely-not-a-real-command-xyz",)
    assert outcome.exit_code is None
    assert outcome.start_error is not None
    assert outcome.start_error.startswith("FileNotFoundError:")


def test_run_empty_argv_is_a_protocol_error(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)

    with pytest.raises(CommandArgumentError):
        registry.execute(_call([]))


def test_run_blank_program_is_a_protocol_error(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)

    with pytest.raises(CommandArgumentError):
        registry.execute(_call(["   "]))


def test_run_cwd_escape_is_a_protocol_error(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)

    with pytest.raises(PathEscapesRootError):
        registry.execute(_call([sys.executable, "-c", "pass"], cwd="../outside"))


def test_run_missing_cwd_is_an_error_result(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)

    result = registry.execute(_call([sys.executable, "-c", "pass"], cwd="missing"))

    assert result.is_error is True
    assert "FileNotFoundError" in result.content


def test_run_timeout_override_is_clamped_to_max(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path, max_timeout_seconds=0.3)

    result = registry.execute(
        _call(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout_seconds=100000,
        )
    )

    assert result.is_error is True
    assert "CommandTimeoutError" in result.content


def test_run_negative_timeout_is_an_error_result(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)

    result = registry.execute(
        _call([sys.executable, "-c", "pass"], timeout_seconds=-1)
    )

    assert result.is_error is True
    assert "ValueError" in result.content


def test_run_requires_argv_argument(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)

    with pytest.raises(ToolParameterError, match="required"):
        registry.execute(ToolCall(id="call-1", name="run", arguments={}))
