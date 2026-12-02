import pytest

from coding_agent.protocol import ToolCall
from coding_agent.tools import (
    ToolParameterError,
    ToolRegistrationError,
    ToolRegistry,
    schema_from_function,
)


def _sequence_tool(argv: list[str]) -> str:
    return ",".join(argv)


def _optional_sequence_tool(argv: list[str] | None = None) -> str:
    return "" if argv is None else ",".join(argv)


def _list_int_tool(argv: list[int]) -> str:
    return "ok"


def _bare_list_tool(argv: list) -> str:
    return "ok"


def _tuple_tool(argv: tuple[str, ...]) -> str:
    return "ok"


def test_schema_derives_list_of_str() -> None:
    schema = schema_from_function(_sequence_tool)
    (parameter,) = schema.parameters

    assert parameter.name == "argv"
    assert parameter.type is list
    assert parameter.element_type is str
    assert parameter.required is True
    assert parameter.nullable is False


def test_schema_derives_optional_list_of_str() -> None:
    schema = schema_from_function(_optional_sequence_tool)
    (parameter,) = schema.parameters

    assert parameter.type is list
    assert parameter.element_type is str
    assert parameter.nullable is True
    assert parameter.required is False


@pytest.mark.parametrize("function", [_list_int_tool, _bare_list_tool, _tuple_tool])
def test_schema_rejects_non_str_sequences(function: object) -> None:
    with pytest.raises(ToolRegistrationError):
        schema_from_function(function)  # type: ignore[arg-type]


def test_execute_accepts_list_of_str() -> None:
    registry = ToolRegistry()
    registry.register("join", _sequence_tool)

    result = registry.execute(
        ToolCall(id="call-1", name="join", arguments={"argv": ["a", "b", "c"]})
    )

    assert result.is_error is False
    assert result.content == "a,b,c"


def test_execute_accepts_empty_list_at_schema_level() -> None:
    # An empty list still matches list[str]; non-empty enforcement is the tool's job.
    registry = ToolRegistry()
    registry.register("join", _sequence_tool)

    result = registry.execute(ToolCall(id="call-1", name="join", arguments={"argv": []}))

    assert result.is_error is False
    assert result.content == ""


@pytest.mark.parametrize(
    "value",
    [
        "a,b",
        ["a", 1],
        ("a",),
        ["a", None],
    ],
)
def test_execute_rejects_non_list_or_non_str_elements(value: object) -> None:
    registry = ToolRegistry()
    registry.register("join", _sequence_tool)

    with pytest.raises(ToolParameterError, match="list\\[str\\]"):
        registry.execute(ToolCall(id="call-1", name="join", arguments={"argv": value}))


def test_execute_missing_required_sequence_reports_error() -> None:
    registry = ToolRegistry()
    registry.register("join", _sequence_tool)

    with pytest.raises(ToolParameterError, match="required"):
        registry.execute(ToolCall(id="call-1", name="join", arguments={}))
