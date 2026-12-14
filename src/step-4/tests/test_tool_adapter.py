"""Tests for converting registered Pydantic tools to Gemini declarations."""

from typing import Literal

import pytest
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from registry.register_tools import register_tools
from registry.tool_registry import ToolRegistry
from tool_adapter import GeminiToolAdapter, UnsupportedSchemaError


def _function_declarations(tool: types.Tool) -> list[types.FunctionDeclaration]:
    declarations = tool.function_declarations
    assert declarations is not None
    return declarations


def _parameters(declaration: types.FunctionDeclaration) -> types.Schema:
    parameters = declaration.parameters
    assert parameters is not None
    return parameters


def _property(schema: types.Schema, name: str) -> types.Schema:
    properties = schema.properties
    assert properties is not None
    property_schema = properties[name]
    assert property_schema is not None
    return property_schema


def test_adapter_converts_all_five_registered_tools() -> None:
    tool = GeminiToolAdapter(register_tools()).to_gemini_tool()
    declarations = _function_declarations(tool)

    assert isinstance(tool, types.Tool)
    assert [declaration.name for declaration in declarations] == [
        "calculate",
        "get_current_datetime",
        "convert_temperature",
        "get_weather",
        "web_search",
    ]
    assert [declaration.description for declaration in declarations] == [
        "Perform basic arithmetic on two finite numbers.",
        "Get the current date and time in an IANA timezone.",
        "Convert a temperature between Celsius, Fahrenheit, and Kelvin.",
        "Retrieve current weather by city or geographic coordinates.",
        "Search the web and return relevant results.",
    ]
    assert all(
        not hasattr(declaration, "function")
        for declaration in declarations
    )


def test_adapter_preserves_parameter_types_required_fields_and_enums() -> None:
    tool = GeminiToolAdapter(register_tools()).to_gemini_tool()
    declarations = {
        declaration.name: declaration
        for declaration in _function_declarations(tool)
    }

    calculator = _parameters(declarations["calculate"])
    assert _property(calculator, "a").type is types.Type.NUMBER
    assert _property(calculator, "b").type is types.Type.NUMBER
    assert _property(calculator, "operation").type is types.Type.STRING
    assert _property(calculator, "operation").enum == [
        "add",
        "subtract",
        "multiply",
        "divide",
    ]
    assert calculator.required == ["a", "b", "operation"]

    datetime = _parameters(declarations["get_current_datetime"])
    assert _property(datetime, "timezone").type is types.Type.STRING
    assert _property(datetime, "timezone").nullable is True
    assert datetime.required is None

    temperature = _parameters(declarations["convert_temperature"])
    assert _property(temperature, "value").type is types.Type.NUMBER
    assert _property(temperature, "from_unit").type is types.Type.STRING
    assert _property(temperature, "to_unit").type is types.Type.STRING
    assert temperature.required == ["value", "from_unit", "to_unit"]
    assert _property(temperature, "from_unit").enum == ["C", "F", "K"]
    assert _property(temperature, "to_unit").enum == ["C", "F", "K"]

    weather = _parameters(declarations["get_weather"])
    assert _property(weather, "city").type is types.Type.STRING
    assert _property(weather, "city").nullable is True
    assert _property(weather, "latitude").type is types.Type.NUMBER
    assert _property(weather, "latitude").nullable is True
    assert _property(weather, "longitude").type is types.Type.NUMBER
    assert _property(weather, "longitude").nullable is True
    assert _property(weather, "units").type is types.Type.STRING
    assert _property(weather, "units").enum == ["metric", "imperial"]
    assert weather.required is None

    web_search = _parameters(declarations["web_search"])
    assert _property(web_search, "query").type is types.Type.STRING
    assert _property(web_search, "max_results").type is types.Type.INTEGER
    assert _property(web_search, "max_results").minimum == 1
    assert _property(web_search, "max_results").maximum == 10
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

    declarations = _function_declarations(adapter.to_gemini_tool())
    assert len(declarations) == 1
    declaration = declarations[0]
    parameters = _parameters(declaration)

    assert declaration.name == "extra_lookup"
    assert declaration.description == "Look up a value in another category."
    assert _property(parameters, "query").type is types.Type.STRING
    assert _property(parameters, "category").enum == ["one", "two"]
    assert parameters.required == ["query", "category"]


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
