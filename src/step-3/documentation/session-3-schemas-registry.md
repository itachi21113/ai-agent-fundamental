# Step 3 — Session 3: Schemas and Registry

Each tool has a Pydantic input model in `schemas/`. Models use strict validation, reject unknown fields, describe their fields, and expose JSON Schema through Pydantic's `model_json_schema()`. Restricted operations, units, and search result limits are constrained by the models.

`WeatherInput` requires exactly one supported location form: a city name, or both latitude and longitude. Coordinates must be finite and within latitude `[-90, 90]` and longitude `[-180, 180]`.

`registry/tool_registry.py` contains generic `RegisteredTool` metadata and `ToolRegistry` operations: registration, duplicate rejection, lookup, and listing. It contains no built-in tool behavior. `registry/register_tools.py` connects the five existing functions to their descriptions and schemas. A caller can pass a separate registry to `register_tools` to register additional tools independently.
