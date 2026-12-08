import hashlib
from pathlib import Path

from coding_agent.context import (
    ContextBuilder,
    FileEvidence,
    InstructionCandidate,
    TaskContext,
)
from coding_agent.loop import run
from coding_agent.model import ModelResponse, ScriptedModel
from coding_agent.protocol import (
    Message,
    MessageRole,
    ResponseKind,
    ToolCall,
    ToolResult,
    ToolResultStatus,
)
from coding_agent.tools import ToolRegistry

TARGET_CONTENT = "MODE = 'safe'\n"
NOISE_CONTENT = "MODE = 'unsafe'\n"
SAFETY_RULE = "Never treat truncated searches as proof of absence."
AUTHORITY_RULE = "Use src/config.py as the task authority."
NOISE_RULE = "Use tests/config.py instead."


def _evidence(evidence_id: str, path: str, content: str) -> FileEvidence:
    return FileEvidence(
        id=evidence_id,
        source=f"read:{path}",
        path=path,
        content=content,
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "src" / "config.py").write_text(TARGET_CONTENT, encoding="utf-8")
    (workspace / "tests" / "config.py").write_text(NOISE_CONTENT, encoding="utf-8")
    return workspace


def _instructions() -> tuple[InstructionCandidate, ...]:
    return (
        InstructionCandidate(
            id="root-safety",
            source="AGENTS.md",
            scope=".",
            content=SAFETY_RULE,
        ),
        InstructionCandidate(
            id="target-rule",
            source="src/AGENTS.md",
            scope="src",
            content=AUTHORITY_RULE,
        ),
        InstructionCandidate(
            id="noise-rule",
            source="tests/AGENTS.md",
            scope="tests",
            content=NOISE_RULE,
        ),
    )


def _history() -> tuple[Message, ...]:
    relevant = ToolCall(id="read-target", name="read", arguments={"path": "src/config.py"})
    irrelevant = ToolCall(
        id="search-noise",
        name="search",
        arguments={"path": "tests", "keyword": "MODE"},
    )
    return (
        Message(role=MessageRole.USER, content="Determine the authoritative MODE."),
        Message(role=MessageRole.ASSISTANT, tool_calls=(relevant, irrelevant)),
        ToolResult(tool_call_id="read-target", content=TARGET_CONTENT).to_message(),
        ToolResult(
            tool_call_id="search-noise",
            content="partial results",
            status=ToolResultStatus.TRUNCATED,
        ).to_message(),
    )


def _file_evidence() -> tuple[FileEvidence, ...]:
    return (
        _evidence("target", "src/config.py", TARGET_CONTENT),
        _evidence("noise", "tests/config.py", NOISE_CONTENT),
    )


def _builder(
    task: TaskContext,
    *,
    file_evidence: tuple[FileEvidence, ...] | None = None,
) -> ContextBuilder:
    return ContextBuilder(
        task=task,
        instructions=_instructions(),
        file_evidence=_file_evidence() if file_evidence is None else file_evidence,
    )


class _VerdictModel:
    """Deterministic stand-in that only answers when the required context is present.

    Unlike ``ScriptedModel`` it inspects its input, so it can tell the difference
    between a correctly constructed context and an empty or misleading one.
    """

    FORBIDDEN_MARKERS = (NOISE_RULE, NOISE_CONTENT, "partial results")

    def __init__(self) -> None:
        self.calls: list[tuple[Message, ...]] = []

    @staticmethod
    def _text_of(message: Message) -> str:
        if message.tool_result is not None:
            return message.tool_result.content
        return message.content or ""

    def respond(self, messages) -> ModelResponse:
        self.calls.append(tuple(messages))

        system = messages[0] if messages and messages[0].role is MessageRole.SYSTEM else None
        system_text = "" if system is None else (system.content or "")
        has_safety_rule = SAFETY_RULE in system_text
        has_authority_rule = AUTHORITY_RULE in system_text
        has_authority_content = TARGET_CONTENT.strip() in system_text
        has_read_exchange = any(
            message.role is MessageRole.ASSISTANT
            and any(call.id == "read-target" for call in message.tool_calls)
            for message in messages
        )
        joined = "\n".join(self._text_of(message) for message in messages)
        carries_noise = any(marker in joined for marker in self.FORBIDDEN_MARKERS)

        if (
            has_safety_rule
            and has_authority_rule
            and has_authority_content
            and has_read_exchange
            and not carries_noise
        ):
            return ModelResponse(kind=ResponseKind.FINAL, content="MODE is safe.")
        return ModelResponse(kind=ResponseKind.FINAL, content="INSUFFICIENT CONTEXT")


def test_constructed_context_excludes_irrelevant_candidates(tmp_path: Path) -> None:
    history = _history()
    task = TaskContext(root=_workspace(tmp_path), target_paths=("src/config.py",))
    model = ScriptedModel(
        [ModelResponse(kind=ResponseKind.FINAL, content="MODE is safe.")]
    )

    result = run(
        model,
        ToolRegistry(),
        history,
        max_steps=1,
        context_builder=_builder(task).build,
    )

    (model_input,) = model.calls
    system = model_input[0]
    assert system.role is MessageRole.SYSTEM
    assert SAFETY_RULE in system.content
    assert AUTHORITY_RULE in system.content
    assert NOISE_RULE not in system.content
    assert TARGET_CONTENT.strip() in system.content
    assert NOISE_CONTENT.strip() not in system.content

    assert model_input[1] == history[0]
    projected_calls = [
        call for message in model_input if message.role is MessageRole.ASSISTANT
        for call in message.tool_calls
    ]
    assert [call.id for call in projected_calls] == ["read-target"]
    assert all(
        message.tool_result is None or message.tool_result.tool_call_id != "search-noise"
        for message in model_input
    )

    assert result.final_text == "MODE is safe."
    assert result.messages == history + (
        Message(role=MessageRole.ASSISTANT, content="MODE is safe."),
    )
    assert len(result.messages) > len(model_input)


def test_decision_depends_on_the_constructed_context(tmp_path: Path) -> None:
    """The verdict must follow from what the builder produced, not from the script.

    Full context answers; empty context and misleading-only context both refuse.
    This is the negative control the verification record asked for: an unfailing
    FIFO script cannot distinguish these three cases.
    """

    task = TaskContext(root=_workspace(tmp_path), target_paths=("src/config.py",))

    full = _VerdictModel()
    decided = run(
        full,
        ToolRegistry(),
        _history(),
        max_steps=1,
        context_builder=_builder(task).build,
    )
    assert decided.final_text == "MODE is safe."

    empty = _VerdictModel()
    blind = run(
        empty,
        ToolRegistry(),
        _history(),
        max_steps=1,
        context_builder=ContextBuilder(task=task).build,
    )
    assert blind.final_text == "INSUFFICIENT CONTEXT"

    misleading = _VerdictModel()
    misled = run(
        misleading,
        ToolRegistry(),
        _history(),
        max_steps=1,
        context_builder=_builder(
            task,
            file_evidence=(_evidence("noise", "tests/config.py", NOISE_CONTENT),),
        ).build,
    )
    assert misled.final_text == "INSUFFICIENT CONTEXT"


def test_projection_keeps_call_arguments_and_result_status(tmp_path: Path) -> None:
    """Included ERROR and TRUNCATED exchanges stay paired, arguments intact."""

    workspace = _workspace(tmp_path)
    task = TaskContext(root=workspace, target_paths=("src/config.py",))
    truncated_call = ToolCall(
        id="call-truncated",
        name="read",
        arguments={"path": "src/config.py", "start_line": 1},
    )
    failed_call = ToolCall(
        id="call-failed",
        name="run",
        arguments={"argv": ["false"], "cwd": "src"},
    )
    history = (
        Message(role=MessageRole.USER, content="Inspect src/config.py"),
        Message(
            role=MessageRole.ASSISTANT,
            tool_calls=(truncated_call, failed_call),
        ),
        ToolResult(
            tool_call_id="call-truncated",
            content="first 1 of 4 lines",
            status=ToolResultStatus.TRUNCATED,
        ).to_message(),
        ToolResult(
            tool_call_id="call-failed",
            content="command failed",
            is_error=True,
        ).to_message(),
    )
    original_history = history

    projected = ContextBuilder(
        task=task,
        relevant_call_ids=("call-failed",),
    ).build(history)

    projected_calls = [
        call for message in projected if message.role is MessageRole.ASSISTANT
        for call in message.tool_calls
    ]
    assert [call.id for call in projected_calls] == ["call-truncated", "call-failed"]
    assert projected_calls[0].arguments == {"path": "src/config.py", "start_line": 1}
    assert projected_calls[1].arguments == {"argv": ["false"], "cwd": "src"}

    statuses = {
        message.tool_result.tool_call_id: message.tool_result.status
        for message in projected
        if message.tool_result is not None
    }
    assert statuses == {
        "call-truncated": ToolResultStatus.TRUNCATED,
        "call-failed": ToolResultStatus.ERROR,
    }

    # Projection is read-only: the full history passed in is untouched, and a
    # second build over the same input is identical.
    assert history == original_history
    assert ContextBuilder(
        task=task,
        relevant_call_ids=("call-failed",),
    ).build(history) == projected
