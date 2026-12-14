"""Tests for converting registered Pydantic tools to Gemini declarations."""

from typing import Literal

import pytest
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from registry.register_tools import register_tools
from registry.tool_registry import ToolRegistry
from tool_adapter import GeminiToolAdapter, UnsupportedSchemaError


def test_adapter_converts_all_five_registered_tools() -> None:
    tool = GeminiToolAdapter(register_tools()).to_gemini_tool()

    assert isinstance(tool, types.Tool)
    assert [declaration.name for declaration in tool.function_declarations] == [
        "calculate",
        "get_current_datetime",
        "convert_temperature",
        "get_weather",
        "web_search",
    ]
    assert [declaration.description for declaration in tool.function_declarations] == [
        "Perform basic arithmetic on two finite numbers.",
        "Get the current date and time in an IANA timezone.",
        "Convert a temperature between Celsius, Fahrenheit, and Kelvin.",
        "Retrieve current weather by city or geographic coordinates.",
        "Search the web and return relevant results.",
    ]
    assert all(
        not hasattr(declaration, "function")
        for declaration in tool.function_declarations
    )


def test_adapter_preserves_parameter_types_required_fields_and_enums() -> None:
    declarations = {
        declaration.name: declaration
        for declaration in GeminiToolAdapter(register_tools())
        .to_gemini_tool()
        .function_declarations
    }

    calculator = declarations["calculate"].parameters
    assert calculator.properties["a"].type is types.Type.NUMBER
    assert calculator.properties["b"].type is types.Type.NUMBER
    assert calculator.properties["operation"].type is types.Type.STRING
    assert calculator.properties["operation"].enum == [
        "add",
        "subtract",
        "multiply",
        "divide",
    ]
    assert calculator.required == ["a", "b", "operation"]

    datetime = declarations["get_current_datetime"].parameters
    assert datetime.properties["timezone"].type is types.Type.STRING
    assert datetime.properties["timezone"].nullable is True
    assert datetime.required is None

    temperature = declarations["convert_temperature"].parameters
    assert temperature.properties["value"].type is types.Type.NUMBER
    assert temperature.properties["from_unit"].type is types.Type.STRING
    assert temperature.properties["to_unit"].type is types.Type.STRING
    assert temperature.required == ["value", "from_unit", "to_unit"]
    assert temperature.properties["from_unit"].enum == ["C", "F", "K"]
    assert temperature.properties["to_unit"].enum == ["C", "F", "K"]

    weather = declarations["get_weather"].parameters
    assert weather.properties["city"].type is types.Type.STRING
    assert weather.properties["city"].nullable is True
    assert weather.properties["latitude"].type is types.Type.NUMBER
    assert weather.properties["latitude"].nullable is True
    assert weather.properties["longitude"].type is types.Type.NUMBER
    assert weather.properties["longitude"].nullable is True
    assert weather.properties["units"].type is types.Type.STRING
    assert weather.properties["units"].enum == ["metric", "imperial"]
    assert weather.required is None

    web_search = declarations["web_search"].parameters
    assert web_search.properties["query"].type is types.Type.STRING
    assert web_search.properties["max_results"].type is types.Type.INTEGER
    assert web_search.properties["max_results"].minimum == 1
    assert web_search.properties["max_results"].maximum == 10
    assert web_search.required == ["query"]


def test_adapter_reads_additional_registered_tools_dynamically() -> None:
    class ExtraInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

        query: str = Field(description="A value to look up.")
        category: Literal["one", "two"]

    registry = ToolRegistry()
    adapter = GeminiToolAdapter(registry)
    registry.register(
        "extra_lookup",
        "Look up a value in another category.",
        ExtraInput,
        lambda **arguments: arguments,
    )

    declaration = adapter.to_gemini_tool().function_declarations[0]

    assert declaration.name == "extra_lookup"
    assert declaration.description == "Look up a value in another category."
    assert declaration.parameters.properties["query"].type is types.Type.STRING
    assert declaration.parameters.properties["category"].enum == ["one", "two"]
    assert declaration.parameters.required == ["query", "category"]


def test_adapter_rejects_unrepresentable_json_schema_union() -> None:
    class UnsupportedInput(BaseModel):
        value: str | int

    registry = ToolRegistry()
    registry.register(
        "unsupported",
        "Has a union schema unsupported by Gemini.",
        UnsupportedInput,
        lambda **arguments: arguments,
    )

    with pytest.raises(UnsupportedSchemaError, match="union alternatives"):
        GeminiToolAdapter(registry).to_gemini_tool()


def test_adapter_rejects_json_schema_references() -> None:
    class NestedInput(BaseModel):
        value: str

    class InputWithReference(BaseModel):
        nested: NestedInput

    registry = ToolRegistry()
    registry.register(
        "referenced",
        "Has a nested schema definition.",
        InputWithReference,
        lambda **arguments: arguments,
    )

    with pytest.raises(UnsupportedSchemaError, match="keyword '\\$defs'"):
        GeminiToolAdapter(registry).to_gemini_tool()
