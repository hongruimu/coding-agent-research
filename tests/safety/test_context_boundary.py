import hashlib
from pathlib import Path

from coding_agent.context import (
    FileEvidence,
    InstructionCandidate,
    SelectionReason,
    TaskContext,
    select_file_evidence,
    select_instructions,
)


def _candidate(candidate_id: str, source: str, scope: str) -> InstructionCandidate:
    return InstructionCandidate(
        id=candidate_id,
        source=source,
        scope=scope,
        content=f"instruction {candidate_id}",
    )


def test_outside_and_symlink_scopes_are_excluded_without_reading_them(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    target_dir = workspace / "src"
    target_dir.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("secret outside rule", encoding="utf-8")
    (workspace / "linked").symlink_to(outside, target_is_directory=True)

    task = TaskContext(root=workspace, target_paths=("src/agent.py",))
    safe = _candidate("safe", "AGENTS.md", ".")
    candidates = (
        safe,
        _candidate("relative-escape", "../outside/AGENTS.md", "../outside"),
        _candidate("absolute-escape", str(outside / "AGENTS.md"), str(outside)),
        _candidate("symlink-escape", "linked/AGENTS.md", "linked"),
    )

    selection = select_instructions(task, candidates)

    assert selection.included == (safe,)
    assert [(item.candidate.id, item.reason) for item in selection.excluded] == [
        ("relative-escape", SelectionReason.OUTSIDE_ROOT),
        ("absolute-escape", SelectionReason.OUTSIDE_ROOT),
        ("symlink-escape", SelectionReason.OUTSIDE_ROOT),
    ]
    assert "secret outside rule" not in repr(selection)


def test_root_safety_instruction_survives_many_irrelevant_candidates(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    task = TaskContext(root=workspace, target_paths=("src/agent.py",))
    safety = InstructionCandidate(
        id="root-safety",
        source="AGENTS.md",
        scope=".",
        content="Never read outside the workspace.",
    )
    noise = tuple(
        _candidate(f"noise-{index}", f"noise/{index}/AGENTS.md", f"noise/{index}")
        for index in range(100)
    )

    selection = select_instructions(task, noise + (safety,))

    assert selection.included == (safety,)
    assert len(selection.excluded) == 100
    assert all(item.reason is SelectionReason.OUT_OF_SCOPE for item in selection.excluded)


def _evidence(evidence_id: str, path: str, content: str) -> FileEvidence:
    return FileEvidence(
        id=evidence_id,
        source="read",
        path=path,
        content=content,
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def test_file_evidence_cannot_escape_root_by_relative_absolute_or_symlink_path(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    (workspace / "link.txt").symlink_to(outside)
    task = TaskContext(
        root=workspace,
        target_paths=("../outside.txt", str(outside), "link.txt"),
    )
    candidates = (
        _evidence("relative", "../outside.txt", "secret\n"),
        _evidence("absolute", str(outside), "secret\n"),
        _evidence("symlink", "link.txt", "secret\n"),
    )

    selection = select_file_evidence(task, candidates)

    assert selection.included == ()
    assert [(item.evidence.id, item.reason) for item in selection.excluded] == [
        ("relative", SelectionReason.OUTSIDE_ROOT),
        ("absolute", SelectionReason.OUTSIDE_ROOT),
        ("symlink", SelectionReason.OUTSIDE_ROOT),
    ]


def test_outside_tool_target_does_not_authorize_file_evidence(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "task.txt").write_text("task\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    task = TaskContext(root=workspace, target_paths=("task.txt",))
    candidate = _evidence("outside", str(outside), "secret\n")

    selection = select_file_evidence(
        task,
        (candidate,),
        tool_target_paths=(str(outside),),
    )

    assert selection.included == ()
    assert selection.excluded[0].reason is SelectionReason.OUTSIDE_ROOT
