"""Adapt registered Pydantic tools to Gemini function declarations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from google.genai import types
from pydantic import ValidationError

from registry.tool_registry import RegisteredTool, ToolRegistry


_JSON_TYPE_TO_GEMINI: dict[str, types.Type] = {
    "array": types.Type.ARRAY,
    "boolean": types.Type.BOOLEAN,
    "integer": types.Type.INTEGER,
    "null": types.Type.NULL,
    "number": types.Type.NUMBER,
    "object": types.Type.OBJECT,
    "string": types.Type.STRING,
}

_SCHEMA_FIELDS = {
    "description": "description",
    "enum": "enum",
    "format": "format",
    "items": "items",
    "maxItems": "max_items",
    "maxLength": "max_length",
    "maxProperties": "max_properties",
    "maximum": "maximum",
    "minItems": "min_items",
    "minLength": "min_length",
    "minProperties": "min_properties",
    "minimum": "minimum",
    "nullable": "nullable",
    "pattern": "pattern",
    "properties": "properties",
    "required": "required",
}

_IGNORED_ANNOTATIONS = {"default", "examples", "title"}


class UnsupportedSchemaError(ValueError):
    """Raised when a Pydantic JSON Schema cannot be represented by Gemini."""


class GeminiToolAdapter:
    """Build Gemini declarations from the tools currently in a registry."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def to_gemini_tool(self) -> types.Tool:
        """Return a Gemini tool containing declarations for registered tools."""
        declarations = [
            self._declaration(tool) for tool in self._registry.list_tools()
        ]
        return types.Tool(function_declarations=declarations)

    @staticmethod
    def _declaration(tool: RegisteredTool) -> types.FunctionDeclaration:
        schema = tool.input_model.model_json_schema()
        parameters = _to_gemini_schema(schema, f"{tool.name} parameters")
        if parameters.get("type") is not types.Type.OBJECT:
            raise UnsupportedSchemaError(
                f"Tool '{tool.name}' input schema must have an object at its root."
            )
        try:
            parameter_schema = types.Schema.model_validate(parameters)
        except ValidationError as exc:
            raise UnsupportedSchemaError(
                f"Tool '{tool.name}' input schema is not supported by Gemini."
            ) from exc

        return types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters=parameter_schema,
        )


def _to_gemini_schema(schema: Any, path: str) -> dict[str, Any]:
    if not isinstance(schema, Mapping):
        raise UnsupportedSchemaError(f"Expected a schema object at {path}.")

    schema_dict = dict(schema)
    if "$ref" in schema_dict or "$defs" in schema_dict:
        keyword = "$ref" if "$ref" in schema_dict else "$defs"
        raise UnsupportedSchemaError(
            f"JSON Schema keyword '{keyword}' is unsupported at {path}."
        )
    if "anyOf" in schema_dict and "type" in schema_dict:
        raise UnsupportedSchemaError(
            f"Combining 'anyOf' with 'type' is unsupported at {path}."
        )

    unsupported = set(schema_dict) - (
        set(_SCHEMA_FIELDS)
        | _IGNORED_ANNOTATIONS
        | {"anyOf", "type", "additionalProperties"}
    )

    if (
        "additionalProperties" in schema_dict
        and schema_dict["additionalProperties"] is not False
    ):
        raise UnsupportedSchemaError(
            f"'additionalProperties' must be false at {path}."
        )

    if unsupported:
        keyword = sorted(unsupported)[0]
        raise UnsupportedSchemaError(
            f"JSON Schema keyword '{keyword}' is unsupported at {path}."
        )

    result: dict[str, Any] = {}
    if "anyOf" in schema_dict:
        alternatives = schema_dict["anyOf"]
        if not isinstance(alternatives, list) or not alternatives:
            raise UnsupportedSchemaError(f"Invalid anyOf schema at {path}.")
        branches = [
            _to_gemini_schema(alternative, f"{path}.anyOf[{index}]")
            for index, alternative in enumerate(alternatives)
        ]
        result.update(_merge_union(branches, path))

    if "type" in schema_dict:
        schema_type = schema_dict["type"]
        if isinstance(schema_type, list):
            without_type = {
                key: value for key, value in schema_dict.items() if key != "type"
            }
            branches = [
                _to_gemini_schema(
                    {**without_type, "type": alternative},
                    f"{path}.type[{index}]",
                )
                for index, alternative in enumerate(schema_type)
            ]
            result.update(_merge_union(branches, path))
        elif isinstance(schema_type, str) and schema_type in _JSON_TYPE_TO_GEMINI:
            result["type"] = _JSON_TYPE_TO_GEMINI[schema_type]
        else:
            raise UnsupportedSchemaError(
                f"Unsupported JSON Schema type {schema_type!r} at {path}."
            )

    for json_name, gemini_name in _SCHEMA_FIELDS.items():
        if json_name not in schema_dict:
            continue
        value = schema_dict[json_name]
        if json_name == "properties":
            if not isinstance(value, Mapping):
                raise UnsupportedSchemaError(
                    f"Expected an object for properties at {path}."
                )
            value = {
                name: _to_gemini_schema(property_schema, f"{path}.{name}")
                for name, property_schema in value.items()
            }
        elif json_name == "items":
            value = _to_gemini_schema(value, f"{path}.items")
        elif json_name == "additionalProperties" and isinstance(value, Mapping):
            value = _to_gemini_schema(value, f"{path}.additionalProperties")
        elif json_name == "enum" and (
            not isinstance(value, list)
            or any(not isinstance(item, str) for item in value)
        ):
            raise UnsupportedSchemaError(
                f"Gemini enums must contain strings at {path}."
            )
        elif json_name == "required" and (
            not isinstance(value, list)
            or any(not isinstance(item, str) for item in value)
        ):
            raise UnsupportedSchemaError(
                f"Expected a list of required property names at {path}."
            )
        result[gemini_name] = value

    return result


def _merge_union(branches: list[dict[str, Any]], path: str) -> dict[str, Any]:
    null_type = _JSON_TYPE_TO_GEMINI["null"]
    null_branches = [branch for branch in branches if branch.get("type") is null_type]
    if any(set(branch) - {"type", "description"} for branch in null_branches):
        raise UnsupportedSchemaError(
            f"Constrained null alternatives are unsupported at {path}."
        )
    non_null = [branch for branch in branches if branch.get("type") is not null_type]
    has_null = len(non_null) != len(branches)
    if not non_null:
        raise UnsupportedSchemaError(
            f"A schema union must include a non-null type at {path}."
        )

    unique_branches: list[dict[str, Any]] = []
    for branch in non_null:
        if branch not in unique_branches:
            unique_branches.append(branch)

    if len(unique_branches) == 1:
        merged = unique_branches[0].copy()
    elif (
        len(unique_branches) == 2
        and {branch.get("type") for branch in unique_branches}
        == {_JSON_TYPE_TO_GEMINI["integer"], _JSON_TYPE_TO_GEMINI["number"]}
        and all(
            {
                key: value
                for key, value in branch.items()
                if key != "type"
            }
            == {
                key: value
                for key, value in unique_branches[0].items()
                if key != "type"
            }
            for branch in unique_branches[1:]
        )
    ):
        merged = unique_branches[0].copy()
        merged["type"] = _JSON_TYPE_TO_GEMINI["number"]
    else:
        raise UnsupportedSchemaError(
            f"JSON Schema union alternatives cannot be represented at {path}."
        )

    if has_null:
        merged["nullable"] = True
    return merged
