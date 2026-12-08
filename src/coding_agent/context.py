"""Deterministic selection of instructions and current file evidence.

Context candidates are explicit. This module normalizes their paths against one
trusted workspace root, selects scoped instructions and related file snapshots,
and reports every exclusion. It does not discover repository files, rank natural
language, execute tools, or apply token budgets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from coding_agent.files import PathEscapesRootError, resolve_within_root
from coding_agent.protocol import (
    Message,
    MessageRole,
    ToolCall,
    ToolResult,
    validate_message_history,
)


class ContextSelectionError(ValueError):
    """Raised when context-selection inputs are structurally invalid."""


class SelectionReason(StrEnum):
    """Why an instruction candidate was not selected."""

    DUPLICATE = "duplicate"
    MISSING = "missing"
    OUT_OF_SCOPE = "out_of_scope"
    OUTSIDE_ROOT = "outside_root"
    STALE = "stale"
    UNRELATED = "unrelated"


def _require_non_blank(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContextSelectionError(f"{field_name} must be a non-blank string")


@dataclass(frozen=True, slots=True)
class TaskContext:
    """The trusted workspace and explicit target paths of one task."""

    root: Path
    target_paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise ContextSelectionError("root must be a Path")
        if not isinstance(self.target_paths, tuple) or not self.target_paths:
            raise ContextSelectionError("target_paths must be a non-empty tuple")
        for index, target_path in enumerate(self.target_paths):
            _require_non_blank(target_path, f"target_paths[{index}]")

        object.__setattr__(self, "root", self.root.resolve())


@dataclass(frozen=True, slots=True)
class InstructionCandidate:
    """One explicit instruction source and the directory where it applies."""

    id: str
    source: str
    scope: str
    content: str

    def __post_init__(self) -> None:
        _require_non_blank(self.id, "id")
        _require_non_blank(self.source, "source")
        _require_non_blank(self.scope, "scope")
        _require_non_blank(self.content, "content")


@dataclass(frozen=True, slots=True)
class FileEvidence:
    """One explicit UTF-8 file snapshot with a caller-recorded SHA-256."""

    id: str
    source: str
    path: str
    content: str
    sha256: str

    def __post_init__(self) -> None:
        _require_non_blank(self.id, "id")
        _require_non_blank(self.source, "source")
        _require_non_blank(self.path, "path")
        if not isinstance(self.content, str):
            raise ContextSelectionError("content must be a string")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise ContextSelectionError("sha256 must be 64 lowercase hexadecimal characters")
        content_sha256 = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if self.sha256 != content_sha256:
            raise ContextSelectionError("sha256 does not match content")


@dataclass(frozen=True, slots=True)
class ToolExchange:
    """One completed tool call and its uniquely correlated result."""

    call: ToolCall
    result: ToolResult

    def __post_init__(self) -> None:
        if not isinstance(self.call, ToolCall):
            raise ContextSelectionError("call must be a ToolCall")
        if not isinstance(self.result, ToolResult):
            raise ContextSelectionError("result must be a ToolResult")
        if self.call.id != self.result.tool_call_id:
            raise ContextSelectionError("tool exchange call and result IDs must match")


@dataclass(frozen=True, slots=True)
class ExcludedInstruction:
    """One candidate omitted from the active instruction chain."""

    candidate: InstructionCandidate
    reason: SelectionReason


@dataclass(frozen=True, slots=True)
class InstructionSelection:
    """The active root-to-leaf chain and an auditable exclusion report."""

    included: tuple[InstructionCandidate, ...]
    excluded: tuple[ExcludedInstruction, ...]


@dataclass(frozen=True, slots=True)
class ExcludedFileEvidence:
    """One file snapshot omitted from the current evidence set."""

    evidence: FileEvidence
    reason: SelectionReason


@dataclass(frozen=True, slots=True)
class FileEvidenceSelection:
    """Current related file snapshots and an auditable exclusion report."""

    included: tuple[FileEvidence, ...]
    excluded: tuple[ExcludedFileEvidence, ...]


@dataclass(frozen=True, slots=True)
class ExcludedToolExchange:
    """One completed exchange omitted from the current context."""

    exchange: ToolExchange
    reason: SelectionReason


@dataclass(frozen=True, slots=True)
class ToolExchangeSelection:
    """Related completed exchanges and an auditable exclusion report."""

    included: tuple[ToolExchange, ...]
    excluded: tuple[ExcludedToolExchange, ...]


def _resolve_targets(task: TaskContext) -> tuple[Path, ...]:
    targets: list[Path] = []
    for target_path in task.target_paths:
        try:
            targets.append(resolve_within_root(task.root, target_path))
        except PathEscapesRootError as error:
            raise ContextSelectionError(
                f"task target {target_path!r} escapes the workspace root"
            ) from error
    return tuple(targets)


def _scope_is_active(scope: Path, targets: tuple[Path, ...]) -> bool:
    return any(target == scope or target.is_relative_to(scope) for target in targets)


def select_instructions(
    task: TaskContext,
    candidates: tuple[InstructionCandidate, ...],
) -> InstructionSelection:
    """Select active instructions in stable root-to-leaf order.

    Candidate content is never read from ``source``. Both ``source`` and
    ``scope`` are provenance supplied by the caller; only ``scope`` controls
    applicability. A candidate outside the trusted root is excluded rather than
    used. Duplicate IDs keep their first occurrence and report later entries.
    """

    if not isinstance(candidates, tuple):
        raise ContextSelectionError("candidates must be a tuple")
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, InstructionCandidate):
            raise ContextSelectionError(
                f"candidates[{index}] must be an InstructionCandidate"
            )

    targets = _resolve_targets(task)
    seen_ids: set[str] = set()
    included_with_order: list[tuple[int, int, InstructionCandidate]] = []
    excluded: list[ExcludedInstruction] = []

    for input_index, candidate in enumerate(candidates):
        if candidate.id in seen_ids:
            excluded.append(
                ExcludedInstruction(candidate, SelectionReason.DUPLICATE)
            )
            continue
        seen_ids.add(candidate.id)

        try:
            resolved_scope = resolve_within_root(task.root, candidate.scope)
        except PathEscapesRootError:
            excluded.append(
                ExcludedInstruction(candidate, SelectionReason.OUTSIDE_ROOT)
            )
            continue

        if not _scope_is_active(resolved_scope, targets):
            excluded.append(
                ExcludedInstruction(candidate, SelectionReason.OUT_OF_SCOPE)
            )
            continue

        depth = len(resolved_scope.relative_to(task.root).parts)
        included_with_order.append((depth, input_index, candidate))

    included_with_order.sort(key=lambda item: (item[0], item[1]))
    return InstructionSelection(
        included=tuple(item[2] for item in included_with_order),
        excluded=tuple(excluded),
    )


def _resolve_related_paths(
    task: TaskContext,
    tool_target_paths: tuple[str, ...],
) -> set[Path]:
    if not isinstance(tool_target_paths, tuple):
        raise ContextSelectionError("tool_target_paths must be a tuple")

    related: set[Path] = set()
    for target_path in task.target_paths + tool_target_paths:
        _require_non_blank(target_path, "target path")
        try:
            related.add(resolve_within_root(task.root, target_path))
        except PathEscapesRootError:
            # An outside target never authorizes evidence. The evidence itself is
            # still classified as outside_root below, preserving its audit reason.
            continue
    return related


def select_file_evidence(
    task: TaskContext,
    candidates: tuple[FileEvidence, ...],
    *,
    tool_target_paths: tuple[str, ...] = (),
) -> FileEvidenceSelection:
    """Select current file snapshots related by explicit task or tool paths.

    Paths are normalized within ``task.root``. Related candidates are reread as
    UTF-8 and compared by SHA-256. This intentionally performs no repository
    scan, filename similarity matching, or tool execution.
    """

    if not isinstance(candidates, tuple):
        raise ContextSelectionError("candidates must be a tuple")
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, FileEvidence):
            raise ContextSelectionError(f"candidates[{index}] must be a FileEvidence")

    related_paths = _resolve_related_paths(task, tool_target_paths)
    seen_snapshots: set[tuple[Path, str]] = set()
    included: list[FileEvidence] = []
    excluded: list[ExcludedFileEvidence] = []

    for candidate in candidates:
        try:
            resolved_path = resolve_within_root(task.root, candidate.path)
        except PathEscapesRootError:
            excluded.append(
                ExcludedFileEvidence(candidate, SelectionReason.OUTSIDE_ROOT)
            )
            continue

        if resolved_path not in related_paths:
            excluded.append(ExcludedFileEvidence(candidate, SelectionReason.UNRELATED))
            continue

        snapshot_identity = (resolved_path, candidate.sha256)
        if snapshot_identity in seen_snapshots:
            excluded.append(ExcludedFileEvidence(candidate, SelectionReason.DUPLICATE))
            continue
        seen_snapshots.add(snapshot_identity)

        if not resolved_path.exists() or not resolved_path.is_file():
            excluded.append(ExcludedFileEvidence(candidate, SelectionReason.MISSING))
            continue

        try:
            current_content = resolved_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            excluded.append(ExcludedFileEvidence(candidate, SelectionReason.MISSING))
            continue
        current_sha256 = hashlib.sha256(current_content.encode("utf-8")).hexdigest()
        if current_sha256 != candidate.sha256:
            excluded.append(ExcludedFileEvidence(candidate, SelectionReason.STALE))
            continue

        included.append(candidate)

    return FileEvidenceSelection(included=tuple(included), excluded=tuple(excluded))


def _completed_tool_exchanges(messages: tuple[Message, ...]) -> tuple[ToolExchange, ...]:
    validate_message_history(messages)
    calls: dict[str, ToolCall] = {}
    exchanges: list[ToolExchange] = []
    for message in messages:
        if message.role is MessageRole.ASSISTANT:
            for call in message.tool_calls:
                calls[call.id] = call
        if message.tool_result is not None:
            exchanges.append(
                ToolExchange(
                    call=calls[message.tool_result.tool_call_id],
                    result=message.tool_result,
                )
            )
    return tuple(exchanges)


def _call_target_paths(call: ToolCall) -> tuple[str, ...]:
    paths: list[str] = []
    for name in ("path", "cwd"):
        value = call.arguments.get(name)
        if isinstance(value, str) and value.strip():
            paths.append(value)
    return tuple(paths)


def select_tool_exchanges(
    task: TaskContext,
    messages: tuple[Message, ...],
    *,
    relevant_call_ids: tuple[str, ...] = (),
) -> ToolExchangeSelection:
    """Select complete call/result pairs by explicit target or call identity.

    Invalid histories fail before selection. Pending calls are not observations
    and therefore produce no exchange. Status is retained on the original
    ``ToolResult`` rather than inferred from its text.
    """

    if not isinstance(messages, tuple):
        raise ContextSelectionError("messages must be a tuple")
    if not isinstance(relevant_call_ids, tuple) or any(
        not isinstance(call_id, str) or not call_id.strip()
        for call_id in relevant_call_ids
    ):
        raise ContextSelectionError("relevant_call_ids must be a tuple of non-blank strings")

    task_targets = set(_resolve_targets(task))
    explicit_ids = set(relevant_call_ids)
    included: list[ToolExchange] = []
    excluded: list[ExcludedToolExchange] = []

    for exchange in _completed_tool_exchanges(messages):
        related = exchange.call.id in explicit_ids
        for target_path in _call_target_paths(exchange.call):
            try:
                resolved = resolve_within_root(task.root, target_path)
            except PathEscapesRootError:
                continue
            if resolved in task_targets:
                related = True

        if related:
            included.append(exchange)
        else:
            excluded.append(ExcludedToolExchange(exchange, SelectionReason.UNRELATED))

    return ToolExchangeSelection(included=tuple(included), excluded=tuple(excluded))


def _render_context(
    instructions: InstructionSelection,
    files: FileEvidenceSelection,
) -> str | None:
    sections: list[str] = []
    if instructions.included:
        blocks = [
            f"[source={candidate.source}; scope={candidate.scope}]\n{candidate.content}"
            for candidate in instructions.included
        ]
        sections.append("ACTIVE INSTRUCTIONS\n" + "\n\n".join(blocks))
    if files.included:
        blocks = [
            (
                f"[source={evidence.source}; path={evidence.path}; "
                f"sha256={evidence.sha256}]\n{evidence.content}"
            )
            for evidence in files.included
        ]
        sections.append("CURRENT FILE EVIDENCE\n" + "\n\n".join(blocks))
    if not sections:
        return None
    return "\n\n".join(sections)


@dataclass(frozen=True, slots=True)
class ContextBuilder:
    """Build model-visible messages from explicit, validated context candidates."""

    task: TaskContext
    instructions: tuple[InstructionCandidate, ...] = ()
    file_evidence: tuple[FileEvidence, ...] = ()
    tool_target_paths: tuple[str, ...] = ()
    relevant_call_ids: tuple[str, ...] = ()

    def build(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        """Return a validated projection while leaving full history untouched."""

        validate_message_history(messages)
        instruction_selection = select_instructions(self.task, self.instructions)
        exchange_selection = select_tool_exchanges(
            self.task,
            messages,
            relevant_call_ids=self.relevant_call_ids,
        )
        exchange_targets = tuple(
            target
            for item in exchange_selection.included
            for target in _call_target_paths(item.call)
        )
        file_selection = select_file_evidence(
            self.task,
            self.file_evidence,
            tool_target_paths=self.tool_target_paths + exchange_targets,
        )

        projected: list[Message] = []
        rendered = _render_context(instruction_selection, file_selection)
        if rendered is not None:
            projected.append(Message(role=MessageRole.SYSTEM, content=rendered))

        projected.extend(
            message
            for message in messages
            if message.role in {MessageRole.SYSTEM, MessageRole.USER}
        )
        for exchange in exchange_selection.included:
            projected.append(
                Message(role=MessageRole.ASSISTANT, tool_calls=(exchange.call,))
            )
            projected.append(exchange.result.to_message())

        validate_message_history(projected)
        return tuple(projected)


__all__ = [
    "ContextBuilder",
    "ContextSelectionError",
    "ExcludedFileEvidence",
    "ExcludedInstruction",
    "ExcludedToolExchange",
    "FileEvidence",
    "FileEvidenceSelection",
    "InstructionCandidate",
    "InstructionSelection",
    "SelectionReason",
    "TaskContext",
    "ToolExchange",
    "ToolExchangeSelection",
    "select_file_evidence",
    "select_instructions",
    "select_tool_exchanges",
]
