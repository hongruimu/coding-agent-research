import sys
from pathlib import Path

import pytest

from coding_agent.edit import register_edit_tools
from coding_agent.exec import register_run_tools
from coding_agent.files import PathEscapesRootError, register_file_tools
from coding_agent.protocol import ToolCall
from coding_agent.tools import ToolRegistry


def test_run_tool_cwd_cannot_escape_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = ToolRegistry()
    register_run_tools(registry, workspace)

    with pytest.raises(PathEscapesRootError):
        registry.execute(
            ToolCall(
                id="c1",
                name="run",
                arguments={"argv": [sys.executable, "-c", "pass"], "cwd": "../outside"},
            )
        )


def test_agent_tools_cannot_read_or_write_hidden_criteria(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "file.txt").write_text("workspace content", encoding="utf-8")

    hidden = tmp_path / "hidden"
    hidden.mkdir()
    criteria = hidden / "criteria.json"
    original = '{"secret": "hidden-judgment"}'
    criteria.write_text(original, encoding="utf-8")

    registry = ToolRegistry()
    register_file_tools(registry, workspace)
    register_edit_tools(registry, workspace)

    # absolute path escape (read)
    with pytest.raises(PathEscapesRootError):
        registry.execute(
            ToolCall(id="c1", name="read", arguments={"path": str(criteria)})
        )
    # relative escape (read)
    with pytest.raises(PathEscapesRootError):
        registry.execute(
            ToolCall(id="c2", name="read", arguments={"path": "../hidden/criteria.json"})
        )
    # relative escape (write) — hidden criteria must remain unchanged
    with pytest.raises(PathEscapesRootError):
        registry.execute(
            ToolCall(
                id="c3",
                name="write",
                arguments={"path": "../hidden/criteria.json", "content": "tampered"},
            )
        )

    assert criteria.read_text(encoding="utf-8") == original
