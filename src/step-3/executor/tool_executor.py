"""Validate, execute, and normalize calls to registered tools."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import ValidationError

from registry.register_tools import tool_registry
from registry.tool_registry import ToolNotFoundError, ToolRegistry
from tools._utils import HttpRequestError

logger = logging.getLogger(__name__)


class ToolExecutionError(Exception):
    """An expected failure raised by a tool implementation."""


class ToolExecutor:
    """Execute any tool registered with a :class:`ToolRegistry`."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self._registry = registry if registry is not None else tool_registry

    def execute(self, tool_name: str, arguments: Any) -> dict[str, Any]:
        """Validate arguments, invoke a tool, and return a stable result shape."""
        try:
            tool = self._registry.get_tool(tool_name)
        except ToolNotFoundError:
            return self._failure(
                tool_name,
                "UNKNOWN_TOOL",
                "The requested tool is not registered.",
            )

        if not isinstance(arguments, Mapping):
            return self._failure(
                tool_name,
                "INVALID_ARGUMENTS",
                "Tool arguments must be an object.",
            )

        try:
            validated = tool.input_model.model_validate(dict(arguments))
        except ValidationError as exc:
            return self._validation_failure(tool_name, exc)

        try:
            result = tool.function(**validated.model_dump())
        except HttpRequestError as exc:
            if exc.kind == "timeout":
                logger.warning("Tool %s timed out.", tool_name)
                return self._failure(
                    tool_name,
                    "TIMEOUT",
                    "The tool request timed out.",
                )
            logger.error("External request failed while executing tool %s.", tool_name)
            return self._failure(
                tool_name,
                "EXTERNAL_API_ERROR",
                "The external service request failed.",
            )
        except (TimeoutError, httpx.TimeoutException):
            logger.warning("Tool %s timed out.", tool_name)
            return self._failure(tool_name, "TIMEOUT", "The tool request timed out.")
        except httpx.HTTPError:
            logger.error("External request failed while executing tool %s.", tool_name)
            return self._failure(
                tool_name,
                "EXTERNAL_API_ERROR",
                "The external service request failed.",
            )
        except ToolExecutionError:
            logger.error("Tool %s reported an execution failure.", tool_name)
            return self._failure(
                tool_name,
                "TOOL_EXECUTION_ERROR",
                "The tool could not complete the requested operation.",
            )
        except Exception as exc:
            logger.exception(
                "Unexpected error while executing tool %s (%s).",
                tool_name,
                type(exc).__name__,
            )
            return self._failure(
                tool_name,
                "INTERNAL_ERROR",
                "An unexpected internal error occurred.",
            )

        if isinstance(result, Mapping) and result.get("ok") is False:
            return self._reported_failure(tool_name, result)

        return {"ok": True, "tool": tool_name, "result": result}

    @staticmethod
    def _validation_failure(tool_name: str, exc: ValidationError) -> dict[str, Any]:
        errors = [
            {"location": list(error["loc"]), "type": error["type"]}
            for error in exc.errors()
        ]
        return ToolExecutor._failure(
            tool_name,
            "VALIDATION_ERROR",
            "Tool arguments did not match the input schema.",
            validation_errors=errors,
        )

    @staticmethod
    def _reported_failure(
        tool_name: str,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        error = result.get("error")
        code = error.get("code") if isinstance(error, Mapping) else None
        external_failure = isinstance(code, str) and (
            code.endswith("_API_ERROR")
            or code.endswith("_SERVICE_UNAVAILABLE")
            or code in {"EXTERNAL_API_ERROR", "EXTERNAL_SERVICE_ERROR"}
        )
        if external_failure:
            return ToolExecutor._failure(
                tool_name,
                "EXTERNAL_API_ERROR",
                "The external service request failed.",
            )
        return ToolExecutor._failure(
            tool_name,
            "TOOL_EXECUTION_ERROR",
            "The tool could not complete the requested operation.",
        )

    @staticmethod
    def _failure(
        tool_name: str,
        code: str,
        message: str,
        **details: Any,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "tool": tool_name,
            "error": {
                "code": code,
                "message": message,
                **details,
            },
        }
