import hashlib
from pathlib import Path

import pytest

from coding_agent.protocol import (
    Message,
    MessageRole,
    ProtocolValidationError,
    ToolCall,
    ToolResult,
    ToolResultStatus,
)
from coding_agent.context import (
    ContextSelectionError,
    FileEvidence,
    InstructionCandidate,
    SelectionReason,
    TaskContext,
    ToolExchange,
    select_file_evidence,
    select_instructions,
    select_tool_exchanges,
)


def _candidate(
    candidate_id: str,
    *,
    source: str,
    scope: str,
    content: str | None = None,
) -> InstructionCandidate:
    return InstructionCandidate(
        id=candidate_id,
        source=source,
        scope=scope,
        content=content or f"instruction {candidate_id}",
    )


def test_selects_active_instructions_root_to_leaf_with_provenance(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "src" / "feature").mkdir(parents=True)
    (workspace / "tests").mkdir()
    task = TaskContext(root=workspace, target_paths=("src/feature/agent.py",))
    candidates = (
        _candidate("leaf", source="src/feature/AGENTS.md", scope="src/feature"),
        _candidate("sibling", source="tests/AGENTS.md", scope="tests"),
        _candidate("root", source="AGENTS.md", scope="."),
        _candidate("src", source="src/AGENTS.md", scope="src"),
    )

    selection = select_instructions(task, candidates)

    assert selection.included == (candidates[2], candidates[3], candidates[0])
    assert [(item.candidate.id, item.reason) for item in selection.excluded] == [
        ("sibling", SelectionReason.OUT_OF_SCOPE)
    ]
    assert selection.included[0].source == "AGENTS.md"
    assert selection.included[-1].scope == "src/feature"


def test_instruction_is_active_when_any_task_target_is_in_scope(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    task = TaskContext(
        root=workspace,
        target_paths=("src/agent.py", "tests/test_agent.py"),
    )
    candidates = (
        _candidate("src", source="src/AGENTS.md", scope="src"),
        _candidate("tests", source="tests/AGENTS.md", scope="tests"),
    )

    selection = select_instructions(task, candidates)

    assert selection.included == candidates
    assert selection.excluded == ()


def test_duplicate_candidate_identity_keeps_first_and_reports_duplicate(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = TaskContext(root=workspace, target_paths=("README.md",))
    first = _candidate("project-rules", source="AGENTS.md", scope=".", content="first")
    duplicate = _candidate(
        "project-rules", source="copy/AGENTS.md", scope=".", content="second"
    )

    selection = select_instructions(task, (first, duplicate))

    assert selection.included == (first,)
    assert [(item.candidate, item.reason) for item in selection.excluded] == [
        (duplicate, SelectionReason.DUPLICATE)
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", ""),
        ("source", "  "),
        ("scope", ""),
        ("content", ""),
    ],
)
def test_instruction_candidate_requires_non_blank_fields(field: str, value: str) -> None:
    values = {
        "id": "rules",
        "source": "AGENTS.md",
        "scope": ".",
        "content": "stay safe",
    }
    values[field] = value

    with pytest.raises(ContextSelectionError, match=field):
        InstructionCandidate(**values)


def test_task_context_requires_at_least_one_target(tmp_path: Path) -> None:
    with pytest.raises(ContextSelectionError, match="target_paths"):
        TaskContext(root=tmp_path, target_paths=())


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _evidence(
    evidence_id: str,
    *,
    path: str,
    content: str,
    source: str = "read",
) -> FileEvidence:
    return FileEvidence(
        id=evidence_id,
        source=source,
        path=path,
        content=content,
        sha256=_digest(content),
    )


def test_selects_current_evidence_for_task_and_tool_targets(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "docs").mkdir()
    (workspace / "src" / "agent.py").write_text("task file\n", encoding="utf-8")
    (workspace / "docs" / "guide.md").write_text("tool file\n", encoding="utf-8")
    (workspace / "other-agent.py").write_text("same name\n", encoding="utf-8")
    task = TaskContext(root=workspace, target_paths=("src/agent.py",))
    direct = _evidence("direct", path="src/agent.py", content="task file\n")
    tool_target = _evidence("tool", path="docs/guide.md", content="tool file\n")
    same_name = _evidence("unrelated", path="other-agent.py", content="same name\n")

    selection = select_file_evidence(
        task,
        (direct, tool_target, same_name),
        tool_target_paths=("docs/guide.md",),
    )

    assert selection.included == (direct, tool_target)
    assert [(item.evidence.id, item.reason) for item in selection.excluded] == [
        ("unrelated", SelectionReason.UNRELATED)
    ]


def test_excludes_duplicate_stale_and_missing_evidence_with_reasons(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "target.txt").write_text("current\n", encoding="utf-8")
    task = TaskContext(root=workspace, target_paths=("target.txt", "missing.txt"))
    current = _evidence("current", path="target.txt", content="current\n")
    duplicate = _evidence("duplicate", path="target.txt", content="current\n")
    stale = _evidence("stale", path="target.txt", content="old\n")
    missing = _evidence("missing", path="missing.txt", content="gone\n")

    selection = select_file_evidence(task, (current, duplicate, stale, missing))

    assert selection.included == (current,)
    assert [(item.evidence.id, item.reason) for item in selection.excluded] == [
        ("duplicate", SelectionReason.DUPLICATE),
        ("stale", SelectionReason.STALE),
        ("missing", SelectionReason.MISSING),
    ]


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("id", "", "id"),
        ("source", " ", "source"),
        ("path", "", "path"),
        ("content", 3, "content"),
        ("sha256", "not-a-digest", "sha256"),
    ],
)
def test_file_evidence_validates_fields(field: str, value: object, match: str) -> None:
    values: dict[str, object] = {
        "id": "file-1",
        "source": "read",
        "path": "README.md",
        "content": "hello",
        "sha256": _digest("hello"),
    }
    values[field] = value

    with pytest.raises(ContextSelectionError, match=match):
        FileEvidence(**values)


def _exchange_history() -> tuple[Message, ...]:
    task_call = ToolCall(id="call-task", name="read", arguments={"path": "src/agent.py"})
    other_call = ToolCall(id="call-other", name="read", arguments={"path": "README.md"})
    explicit_call = ToolCall(id="call-explicit", name="run", arguments={"cwd": "."})
    return (
        Message(role=MessageRole.USER, content="Fix src/agent.py"),
        Message(
            role=MessageRole.ASSISTANT,
            tool_calls=(task_call, other_call, explicit_call),
        ),
        ToolResult(tool_call_id="call-task", content="source").to_message(),
        ToolResult(
            tool_call_id="call-other",
            content="partial search",
            status=ToolResultStatus.TRUNCATED,
        ).to_message(),
        ToolResult(
            tool_call_id="call-explicit",
            content="command failed",
            is_error=True,
        ).to_message(),
    )


def test_selects_complete_tool_exchanges_by_target_or_explicit_call_id(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    task = TaskContext(root=workspace, target_paths=("src/agent.py",))

    selection = select_tool_exchanges(
        task,
        _exchange_history(),
        relevant_call_ids=("call-explicit",),
    )

    assert selection.included == (
        ToolExchange(
            call=ToolCall(
                id="call-task", name="read", arguments={"path": "src/agent.py"}
            ),
            result=ToolResult(tool_call_id="call-task", content="source"),
        ),
        ToolExchange(
            call=ToolCall(id="call-explicit", name="run", arguments={"cwd": "."}),
            result=ToolResult(
                tool_call_id="call-explicit",
                content="command failed",
                is_error=True,
            ),
        ),
    )
    assert selection.included[1].result.status is ToolResultStatus.ERROR
    assert [(item.exchange.call.id, item.reason) for item in selection.excluded] == [
        ("call-other", SelectionReason.UNRELATED)
    ]
    assert selection.excluded[0].exchange.result.status is ToolResultStatus.TRUNCATED


def test_pending_call_is_not_selected_as_an_observation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = TaskContext(root=workspace, target_paths=("target.txt",))
    call = ToolCall(id="pending", name="read", arguments={"path": "target.txt"})
    history = (Message(role=MessageRole.ASSISTANT, tool_calls=(call,)),)

    selection = select_tool_exchanges(task, history)

    assert selection.included == ()
    assert selection.excluded == ()


def test_invalid_orphan_and_duplicate_results_are_rejected_before_selection(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = TaskContext(root=workspace, target_paths=("target.txt",))
    call = ToolCall(id="call-1", name="read", arguments={"path": "target.txt"})
    result = ToolResult(tool_call_id="call-1", content="content").to_message()

    with pytest.raises(ProtocolValidationError, match="unknown"):
        select_tool_exchanges(task, (result,))

    with pytest.raises(ProtocolValidationError, match="duplicate result"):
        select_tool_exchanges(
            task,
            (Message(role=MessageRole.ASSISTANT, tool_calls=(call,)), result, result),
        )
