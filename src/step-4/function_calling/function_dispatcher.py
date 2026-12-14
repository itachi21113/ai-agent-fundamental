"""Dispatch Gemini function calls through the shared tool executor."""

from __future__ import annotations

from typing import Any

from executor import ToolExecutor


class FunctionDispatcher:
    """Forward function requests to the existing validated tool executor."""

    def __init__(self, executor: ToolExecutor) -> None:
        self._executor = executor

    def dispatch(self, function_name: str, arguments: Any) -> dict[str, Any]:
        """Execute a named function through ToolExecutor and return its result."""
        return self._executor.execute(function_name, arguments)
