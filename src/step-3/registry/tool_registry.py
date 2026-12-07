"""Generic registry for tools callable with validated Pydantic inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel


ToolFunction = Callable[..., Any]


@dataclass(frozen=True)
class RegisteredTool:
    """Execution metadata for one registered tool."""

    name: str
    description: str
    input_model: type[BaseModel]
    function: ToolFunction


class ToolNotFoundError(LookupError):
    """Raised when a registry lookup refers to an unknown tool."""


class ToolRegistry:
    """Store tool metadata without embedding tool-specific behavior."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        function: ToolFunction,
    ) -> RegisteredTool:
        """Register a tool, rejecting empty metadata and duplicate names."""
        if not name.strip():
            raise ValueError("Tool name must not be empty.")
        if not description.strip():
            raise ValueError("Tool description must not be empty.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        if not issubclass(input_model, BaseModel):
            raise TypeError("Tool input_model must be a Pydantic BaseModel.")

        tool = RegisteredTool(name, description, input_model, function)
        self._tools[name] = tool
        return tool

    def get_tool(self, name: str) -> RegisteredTool:
        """Retrieve a registered tool by name."""
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"Unknown tool '{name}'.") from None

    def list_tools(self) -> list[RegisteredTool]:
        """Return registered tools in registration order."""
        return list(self._tools.values())
