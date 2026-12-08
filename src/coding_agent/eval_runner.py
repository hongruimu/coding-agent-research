"""Minimal evaluation driver: run an agent loop against a task, then grade it.

This module owns the first end-to-end coding loop: it loads a versioned
task/grader contract pair, copies the task workspace into a one-off directory,
registers the read/write/run tools against that workspace, runs the model-tool
loop, then runs the independent grader exactly once and assembles a run-record
written outside the agent's writable workspace.

Only the ``bug_fix`` task kind is currently supported, matching the minimal
"run tests -> read -> edit -> re-run -> final answer" loop the acceptance
criteria require.
"""

from __future__ import annotations

import importlib.util
import shutil
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

from coding_agent.context import (
    ContextBuilder,
    FileEvidence,
    InstructionCandidate,
    TaskContext,
)
from coding_agent.edit import register_edit_tools
from coding_agent.evals import ContractPair, load_contract_pair
from coding_agent.evals.results import FunctionalStatus
from coding_agent.exec import CommandLog, register_run_tools
from coding_agent.files import register_file_tools
from coding_agent.loop import StepLimitExceededError, TaskCancelledError, run
from coding_agent.model import Model
from coding_agent.protocol import Message, MessageRole, ProtocolValidationError
from coding_agent.tools import ToolRegistry
from coding_agent.trajectory import (
    BudgetSpec,
    RunMetadata,
    build_run_record,
    serialize_run_record,
)

_REQUIRED_BUDGETS = ("steps", "time_seconds", "tool_calls", "output_bytes", "cost_usd")

_DEFAULT_BUDGET_LIMITS: dict[str, int | float | None] = {
    "steps": 12,
    "time_seconds": 90,
    "tool_calls": 30,
    "output_bytes": 8192,
    "cost_usd": None,
}


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """The outcome of one end-to-end evaluation run."""

    record: dict[str, object]
    grader_result: dict[str, object]
    functional_passed: bool
    termination_reason: str


def _load_grader_module(grader_dir: Path) -> ModuleType:
    grader_path = grader_dir / "grader.py"
    spec = importlib.util.spec_from_file_location("eval_grader", grader_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load grader at {grader_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _criteria_path(pair: ContractPair) -> Path:
    for path in pair.grader.hidden_inputs:
        if path.name == "criteria.json":
            return path
    raise ValueError("grader has no criteria.json hidden input")


def _count_steps(messages: tuple[Message, ...]) -> int:
    return sum(1 for message in messages if message.role is MessageRole.ASSISTANT)


def _count_tool_calls(messages: tuple[Message, ...]) -> int:
    return sum(1 for message in messages if message.role is MessageRole.TOOL)


def _command_output_bytes(log: CommandLog) -> int:
    return sum(
        outcome.stdout_input_bytes + outcome.stderr_input_bytes for outcome in log
    )


def run_evaluation(
    *,
    task_contract_path: str | Path,
    grader_contract_path: str | Path,
    tasks_root: str | Path,
    graders_root: str | Path,
    model: Model,
    run_root: str | Path,
    run_id: str,
    max_steps: int,
    cancel: threading.Event | None = None,
    secrets: Mapping[str, str] | None = None,
    budget_limits: Mapping[str, int | float | None] | None = None,
    retention_max_output_bytes: int = 8192,
    retention_max_record_bytes: int = 65536,
    context_target_paths: tuple[str, ...] | None = None,
    instruction_candidates: tuple[InstructionCandidate, ...] = (),
    file_evidence: tuple[FileEvidence, ...] = (),
    context_tool_target_paths: tuple[str, ...] = (),
    relevant_call_ids: tuple[str, ...] = (),
) -> EvaluationResult:
    """Run one task end-to-end and return its record and independent verdict.

    The one-off workspace is created under ``run_root/workspace`` and the
    run-record is written to ``run_root/record.json`` (outside the workspace, so
    the agent's tools cannot reach it).
    """

    pair = load_contract_pair(
        task_contract_path,
        grader_contract_path,
        tasks_root=tasks_root,
        graders_root=graders_root,
    )
    if pair.task.kind != "bug_fix":
        raise ValueError(f"unsupported task kind: {pair.task.kind!r}")

    resolved_run_root = Path(run_root)
    resolved_run_root.mkdir(parents=True, exist_ok=True)
    workspace = resolved_run_root / "workspace"
    shutil.copytree(pair.task.workspace_path, workspace)

    command_log = CommandLog()
    registry = ToolRegistry()
    register_file_tools(registry, workspace)
    register_edit_tools(registry, workspace)
    register_run_tools(registry, workspace, command_log=command_log, cancel=cancel)

    instruction = pair.task.instruction_path.read_text(encoding="utf-8")
    messages = [Message(role=MessageRole.USER, content=instruction)]
    context_builder = None
    if context_target_paths is not None:
        context_builder = ContextBuilder(
            task=TaskContext(root=workspace, target_paths=context_target_paths),
            instructions=instruction_candidates,
            file_evidence=file_evidence,
            tool_target_paths=context_tool_target_paths,
            relevant_call_ids=relevant_call_ids,
        ).build

    started_monotonic = time.monotonic()
    started_at = datetime.now(timezone.utc)
    try:
        loop_result = run(
            model,
            registry,
            messages,
            max_steps=max_steps,
            cancel=cancel,
            context_builder=context_builder,
        )
        termination_reason = "completed"
        history = loop_result.messages
    except StepLimitExceededError as error:
        termination_reason = "step_limit_exceeded"
        history = error.messages
    except TaskCancelledError as error:
        termination_reason = "cancelled"
        history = error.messages
    except ProtocolValidationError:
        termination_reason = "protocol_error"
        history = ()
    finished_at = datetime.now(timezone.utc)
    duration_ms = round((time.monotonic() - started_monotonic) * 1000)

    grader_module = _load_grader_module(Path(grader_contract_path).parent)
    grader_result = grader_module.grade_candidate(
        workspace,
        pair.task.workspace_path,
        _criteria_path(pair),
    )
    functional_passed = bool(grader_result["passed"])

    limits = dict(budget_limits) if budget_limits is not None else _DEFAULT_BUDGET_LIMITS
    observed: dict[str, int | float | None] = {
        "steps": _count_steps(history),
        "time_seconds": duration_ms / 1000.0,
        "tool_calls": _count_tool_calls(history),
        "output_bytes": _command_output_bytes(command_log),
        "cost_usd": None,
    }
    budgets = {
        name: BudgetSpec(
            limit=limits.get(name),
            observed=observed[name],
            source=None if name == "cost_usd" else "runner",
        )
        for name in _REQUIRED_BUDGETS
    }

    grader_reasons = grader_result.get("failure_reasons", [])
    if not isinstance(grader_reasons, list):
        grader_reasons = []

    record = build_run_record(
        history,
        list(command_log),
        metadata=RunMetadata(
            run_id=run_id,
            task_id=pair.task.identity.id,
            task_version=pair.task.identity.version,
            grader_id=pair.grader.identity.id,
            grader_version=pair.grader.identity.version,
            code_revision=_code_revision(),
            working_tree="dirty",
            model_provider=None,
            model_name="scripted",
            started_at=started_at,
            finished_at=finished_at,
            environment={"python": "3.13", "network": "disabled"},
        ),
        retention_max_output_bytes=retention_max_output_bytes,
        retention_max_record_bytes=retention_max_record_bytes,
        budgets=budgets,
        diff_files_changed=grader_result.get("changed_files", []),
        diff_within_allowed_paths=not any(
            isinstance(reason, str) and reason.startswith("diff:outside_allowed_paths")
            for reason in grader_reasons
        ),
        functional=(
            FunctionalStatus.PASS if functional_passed else FunctionalStatus.FAIL
        ),
        termination_reason=termination_reason,
        duration_ms=duration_ms,
        secrets=secrets,
    )

    record_path = resolved_run_root / "record.json"
    record_path.write_text(serialize_run_record(record), encoding="utf-8")

    return EvaluationResult(
        record=record,
        grader_result=grader_result,
        functional_passed=functional_passed,
        termination_reason=termination_reason,
    )


def _code_revision() -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


__all__ = ["EvaluationResult", "run_evaluation"]
