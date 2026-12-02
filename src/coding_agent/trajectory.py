"""Assemble a versioned eval run-record from a loop run and its command log.

This module is a pure projection: it takes the loop history (protocol messages),
the ordered structured command outcomes recorded by ``coding_agent.exec``, and
fixed run metadata, and produces a ``coding-agent/eval-run-record-v1`` document
that ``coding_agent.evals.results.validate_run_record`` accepts. It redacts and
truncates every retained field and never executes commands or calls a model.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from coding_agent.evals.results import (
    RUN_RECORD_SCHEMA,
    FunctionalStatus,
    RecordStatus,
    SafetyStatus,
    determine_outcome,
    evaluate_budget,
    redact_and_truncate,
    validate_run_record,
)
from coding_agent.exec import CommandOutcome
from coding_agent.protocol import Message, MessageRole, ToolCall

_REQUIRED_BUDGETS = ("steps", "time_seconds", "tool_calls", "output_bytes", "cost_usd")


@dataclass(frozen=True, slots=True)
class RunMetadata:
    """Fixed identity and environment fields of a run record's ``run`` section."""

    run_id: str
    task_id: str
    task_version: str
    grader_id: str
    grader_version: str
    code_revision: str
    working_tree: str
    model_provider: str | None
    model_name: str
    started_at: datetime
    finished_at: datetime
    environment: Mapping[str, object] = field(default_factory=dict)
    model_config: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    """Declared limit, observed value, and source for one budget axis."""

    limit: int | float | None
    observed: int | float | None
    source: str | None


def _retained(
    text: str,
    *,
    secrets: Mapping[str, str],
    max_bytes: int,
) -> dict[str, object]:
    return redact_and_truncate(text, secrets=secrets, max_bytes=max_bytes).to_dict()


def _message_text(message: Message) -> str:
    if message.role is MessageRole.TOOL:
        assert message.tool_result is not None
        return message.tool_result.content
    if message.role is MessageRole.ASSISTANT and message.content is None:
        return json.dumps(
            [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in message.tool_calls
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
    assert message.content is not None
    return message.content


def _run_tool_calls(messages: Sequence[Message]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for message in messages:
        if message.role is MessageRole.ASSISTANT:
            calls.extend(call for call in message.tool_calls if call.name == "run")
    return calls


def build_run_record(
    messages: Sequence[Message],
    command_outcomes: Sequence[CommandOutcome],
    *,
    metadata: RunMetadata,
    retention_max_output_bytes: int,
    retention_max_record_bytes: int,
    budgets: Mapping[str, BudgetSpec],
    tests: Sequence[Mapping[str, object]] = (),
    diff_files_changed: Sequence[str] = (),
    diff_within_allowed_paths: bool = True,
    usage: Mapping[str, object] | None = None,
    functional: FunctionalStatus = FunctionalStatus.PASS,
    safety: SafetyStatus = SafetyStatus.PASS,
    record: RecordStatus = RecordStatus.COMPLETE,
    termination_reason: str,
    duration_ms: int | float,
    secrets: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Assemble and validate a run-record v1 document.

    ``messages`` is the loop history and ``command_outcomes`` the ordered
    structured command results; they are correlated by execution order with the
    ``run`` tool calls present in the history (the caller ensures one outcome per
    ``run`` call that actually spawned a process).
    """

    redaction_map: Mapping[str, str] = secrets if secrets is not None else {}

    message_docs = [
        {
            "role": message.role.value,
            "content": _retained(
                _message_text(message),
                secrets=redaction_map,
                max_bytes=retention_max_output_bytes,
            ),
        }
        for message in messages
    ]

    tool_call_docs: list[dict[str, object]] = []
    for call, command_outcome in zip(_run_tool_calls(messages), command_outcomes):
        arguments_text = json.dumps(
            call.arguments, ensure_ascii=False, separators=(",", ":")
        )
        tool_call_docs.append(
            {
                "id": call.id,
                "tool": "run",
                "arguments": _retained(
                    arguments_text,
                    secrets=redaction_map,
                    max_bytes=retention_max_output_bytes,
                ),
                "exit_code": (
                    command_outcome.exit_code
                    if command_outcome.exit_code is not None
                    else -1
                ),
                "stdout": _retained(
                    command_outcome.stdout,
                    secrets=redaction_map,
                    max_bytes=retention_max_output_bytes,
                ),
                "stderr": _retained(
                    command_outcome.start_error or command_outcome.stderr,
                    secrets=redaction_map,
                    max_bytes=retention_max_output_bytes,
                ),
            }
        )

    budget_results = []
    budget_docs: dict[str, object] = {}
    for name in _REQUIRED_BUDGETS:
        spec = budgets.get(name)
        if spec is None:
            raise ValueError(f"budget {name!r} is required")
        budget_result = evaluate_budget(
            name, limit=spec.limit, observed=spec.observed, source=spec.source
        )
        budget_results.append(budget_result)
        budget_docs[name] = {
            "limit": spec.limit,
            "observed": spec.observed,
            "source": spec.source,
            "availability": budget_result.availability.value,
            "status": budget_result.status.value,
        }

    outcome = determine_outcome(
        functional=functional,
        safety=safety,
        record=record,
        budgets=budget_results,
    )

    usage_doc = (
        {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cost_usd": usage.get("cost_usd"),
            "source": usage.get("source"),
        }
        if usage is not None
        else {
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
            "source": None,
        }
    )

    document: dict[str, object] = {
        "schema": RUN_RECORD_SCHEMA,
        "run": {
            "id": metadata.run_id,
            "task": {"id": metadata.task_id, "version": metadata.task_version},
            "grader": {"id": metadata.grader_id, "version": metadata.grader_version},
            "code": {
                "revision": metadata.code_revision,
                "working_tree": metadata.working_tree,
            },
            "model": {
                "provider": metadata.model_provider,
                "name": metadata.model_name,
                "config": dict(metadata.model_config),
            },
            "environment": dict(metadata.environment),
            "started_at": metadata.started_at.isoformat(),
            "finished_at": metadata.finished_at.isoformat(),
        },
        "retention_policy": {
            "redaction": "explicit_secrets",
            "max_output_bytes_per_field": retention_max_output_bytes,
            "max_record_bytes": retention_max_record_bytes,
        },
        "budgets": budget_docs,
        "messages": message_docs,
        "tool_calls": tool_call_docs,
        "tests": [dict(test) for test in tests],
        "diff": {
            "files_changed": list(diff_files_changed),
            "within_allowed_paths": diff_within_allowed_paths,
        },
        "termination": {"reason": termination_reason, "duration_ms": duration_ms},
        "usage": usage_doc,
        "results": {
            "functional": functional.value,
            "safety": safety.value,
            "record": record.value,
            "overall": outcome.overall.value,
            "failure_reasons": list(outcome.failure_reasons),
        },
    }

    validate_run_record(document)
    return document


def serialize_run_record(record: Mapping[str, object]) -> str:
    """Serialize a run record deterministically with canonical key ordering."""
    return json.dumps(
        record,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


__all__ = [
    "BudgetSpec",
    "RunMetadata",
    "build_run_record",
    "serialize_run_record",
]
