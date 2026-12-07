"""Tests for generic tool registration and lookup."""

import pytest
from pydantic import BaseModel, ConfigDict

from registry.tool_registry import ToolNotFoundError, ToolRegistry


class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


def example_tool() -> str:
    return "ready"


def test_register_retrieve_and_list_tools() -> None:
    registry = ToolRegistry()

    registered = registry.register(
        "example",
        "A test tool.",
        EmptyInput,
        example_tool,
    )

    assert registry.get_tool("example") is registered
    assert registry.list_tools() == [registered]
    assert registered.function() == "ready"
    assert registered.input_model is EmptyInput


def test_registry_rejects_duplicate_name() -> None:
    registry = ToolRegistry()
    registry.register("example", "A test tool.", EmptyInput, example_tool)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("example", "Another tool.", EmptyInput, example_tool)


def test_registry_rejects_unknown_name() -> None:
    with pytest.raises(ToolNotFoundError, match="Unknown tool"):
        ToolRegistry().get_tool("missing")


def test_register_tools_connects_all_five_builtin_tools() -> None:
    from registry.register_tools import register_tools

    registry = register_tools()

    assert [tool.name for tool in registry.list_tools()] == [
        "calculate",
        "get_current_datetime",
        "convert_temperature",
        "get_weather",
        "web_search",
    ]
