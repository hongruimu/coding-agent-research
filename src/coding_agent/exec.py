"""Controlled command execution with a root boundary and safety limits.

This module owns the first command-execution capability: the ``run`` tool runs a
foreground command given as an argv list (never a shell string) inside a
workspace-root subdirectory, bounded by a wall-clock timeout and per-stream
output limits. A timeout kills the command's whole process group. Output beyond
the limit is truncated and marked. Error layering follows the frozen semantics:

* an invalid command (empty argv or a blank program) and an out-of-root ``cwd``
  are protocol errors (they propagate and stop the loop);
* a missing executable or a timeout are error results the model can recover from;
* a non-zero exit code and truncated output are normal results;
* a cancelled command kills its process group and returns "command cancelled".
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from coding_agent.files import resolve_within_root
from coding_agent.protocol import ProtocolValidationError, ToolResultStatus
from coding_agent.tools import ToolOutput, ToolRegistry


class CommandArgumentError(ProtocolValidationError):
    """Raised when a run tool call has an empty or blank program (argv)."""

    def __init__(self, argv: list[str]) -> None:
        super().__init__(
            f"command argv must be non-empty with a non-blank program: {argv!r}"
        )
        self.argv = argv


class CommandTimeoutError(Exception):
    """Raised (as an error result) when a command exceeds its wall-clock timeout."""

    def __init__(self, argv: list[str], timeout_seconds: float) -> None:
        super().__init__(f"command timed out after {timeout_seconds}s: {argv!r}")
        self.argv = argv
        self.timeout_seconds = timeout_seconds


class CommandStartError(Exception):
    """Raised (as an error result) after a failed process start is recorded."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """The structured, non-model-facing result of one command execution."""

    argv: tuple[str, ...]
    cwd: str | None
    exit_code: int | None
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    stdout_input_bytes: int
    stderr_input_bytes: int
    timed_out: bool
    duration_ms: int
    cancelled: bool = False
    start_error: str | None = None


class CommandLog:
    """Ordered side-channel of structured command outcomes for trajectory recording."""

    def __init__(self) -> None:
        self._outcomes: list[CommandOutcome] = []

    def append(self, outcome: CommandOutcome) -> None:
        self._outcomes.append(outcome)

    def __iter__(self):
        return iter(self._outcomes)

    def __len__(self) -> int:
        return len(self._outcomes)


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()


def _read_output(stream, max_bytes: int) -> tuple[str, int, bool]:
    """Return ``(text, input_bytes, truncated)`` for one completed output stream."""
    stream.flush()
    input_bytes = stream.seek(0, os.SEEK_END)
    stream.seek(0)
    payload = stream.read(max_bytes)
    text = payload.decode("utf-8", errors="ignore")
    return text, input_bytes, input_bytes > max_bytes


def _run_process(
    argv: list[str],
    *,
    cwd: str | None,
    run_dir: Path,
    timeout_seconds: float,
    max_output_bytes: int,
    cancel: threading.Event | None = None,
) -> CommandOutcome:
    started = time.monotonic()
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            process = subprocess.Popen(
                argv,
                cwd=str(run_dir),
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=os.name == "posix",
            )
        except OSError as error:
            return CommandOutcome(
                argv=tuple(argv),
                cwd=cwd,
                exit_code=None,
                stdout="",
                stderr="",
                stdout_truncated=False,
                stderr_truncated=False,
                stdout_input_bytes=0,
                stderr_input_bytes=0,
                timed_out=False,
                duration_ms=round((time.monotonic() - started) * 1000),
                start_error=f"{type(error).__name__}: {error}",
            )

        deadline = started + timeout_seconds
        timed_out = False
        cancelled = False
        while True:
            if cancel is not None and cancel.is_set():
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                process.wait(timeout=min(0.05, remaining))
                break
            except subprocess.TimeoutExpired:
                continue

        if timed_out or cancelled:
            _terminate_process_group(process)
            process.wait()
            exit_code = None
        else:
            exit_code = process.returncode

        stdout, stdout_input, stdout_truncated = _read_output(stdout_file, max_output_bytes)
        stderr, stderr_input, stderr_truncated = _read_output(stderr_file, max_output_bytes)

    return CommandOutcome(
        argv=tuple(argv),
        cwd=cwd,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
        stdout_input_bytes=stdout_input,
        stderr_input_bytes=stderr_input,
        timed_out=timed_out,
        duration_ms=round((time.monotonic() - started) * 1000),
        cancelled=cancelled,
    )


def _format_stream(text: str, *, truncated: bool, input_bytes: int, name: str) -> str:
    if not truncated:
        return text
    stored_bytes = len(text.encode("utf-8"))
    return f"{text}\n[truncated: {name} stored {stored_bytes} of {input_bytes} bytes]"


def _format_outcome(outcome: CommandOutcome) -> str:
    return "\n".join(
        [
            f"exit_code: {outcome.exit_code}",
            "stdout:",
            _format_stream(
                outcome.stdout,
                truncated=outcome.stdout_truncated,
                input_bytes=outcome.stdout_input_bytes,
                name="stdout",
            ),
            "stderr:",
            _format_stream(
                outcome.stderr,
                truncated=outcome.stderr_truncated,
                input_bytes=outcome.stderr_input_bytes,
                name="stderr",
            ),
        ]
    )


def register_run_tools(
    registry: ToolRegistry,
    root: str | Path,
    *,
    default_timeout_seconds: float = 30.0,
    max_timeout_seconds: float = 300.0,
    max_output_bytes: int = 65536,
    command_log: CommandLog | None = None,
    cancel: threading.Event | None = None,
) -> None:
    """Register the ``run`` command tool against *root*.

    ``root`` is resolved once and closed over; the model can only run commands
    in a subdirectory of it via the optional ``cwd`` argument. The timeout and
    output limits are bound here, not exposed to the model as unbounded knobs.
    When ``cancel`` is set during a run, the command's process group is killed
    and the tool returns "command cancelled" so the loop can stop.
    """

    resolved_root = Path(root).resolve()
    log = command_log if command_log is not None else CommandLog()

    def run_command(
        argv: list[str],
        cwd: str | None = None,
        timeout_seconds: float | None = None,
    ) -> ToolOutput:
        if not argv or not argv[0].strip():
            raise CommandArgumentError(argv)

        run_dir = resolved_root
        record_cwd = None
        if cwd is not None:
            run_dir = resolve_within_root(resolved_root, cwd)
            if not run_dir.exists():
                raise FileNotFoundError(f"no such directory: {cwd!r}")
            if not run_dir.is_dir():
                raise NotADirectoryError(f"not a directory: {cwd!r}")
            record_cwd = cwd

        timeout = default_timeout_seconds if timeout_seconds is None else timeout_seconds
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
        ):
            raise ValueError(
                f"timeout_seconds must be a positive number, got {timeout_seconds!r}"
            )
        timeout = min(timeout, max_timeout_seconds)

        outcome = _run_process(
            argv,
            cwd=record_cwd,
            run_dir=run_dir,
            timeout_seconds=timeout,
            max_output_bytes=max_output_bytes,
            cancel=cancel,
        )
        log.append(outcome)
        if outcome.start_error is not None:
            raise CommandStartError(outcome.start_error)
        if outcome.timed_out:
            raise CommandTimeoutError(argv, timeout)
        if outcome.cancelled:
            return "command cancelled"
        content = _format_outcome(outcome)
        if outcome.stdout_truncated or outcome.stderr_truncated:
            return content, ToolResultStatus.TRUNCATED
        return content

    registry.register("run", run_command)


__all__ = [
    "CommandArgumentError",
    "CommandLog",
    "CommandOutcome",
    "CommandStartError",
    "CommandTimeoutError",
    "register_run_tools",
]
