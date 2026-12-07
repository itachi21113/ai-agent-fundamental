"""Tests for generic tool execution and normalized errors."""

from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from executor import ToolExecutionError, ToolExecutor
from registry.register_tools import tool_registry
from registry.tool_registry import ToolRegistry
from tools._utils import HttpRequestError, error_response


class ValueInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: int = Field(description="An integer value.")


class NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def double(value: int) -> dict[str, int]:
    return {"value": value * 2}


def test_builtin_tools_execute_through_central_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test-weather-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-search-key")
    weather_data = {
        "name": "Pune",
        "main": {"temp": 28, "feels_like": 29, "humidity": 60},
        "weather": [{"description": "clear sky"}],
    }

    def fake_request(url: str, **kwargs: object) -> dict[str, object]:
        if "openweathermap" in url:
            return weather_data
        return {
            "results": [
                {"title": "Result", "url": "https://example.test", "content": "Snippet"}
            ]
        }

    executor = ToolExecutor()
    with patch("tools.weather.request_json", side_effect=fake_request), patch(
        "tools.web_search.request_json", side_effect=fake_request
    ):
        results = [
            executor.execute("calculate", {"a": 3, "b": 4, "operation": "add"}),
            executor.execute("get_current_datetime", {"timezone": "UTC"}),
            executor.execute(
                "convert_temperature",
                {"value": 0, "from_unit": "C", "to_unit": "F"},
            ),
            executor.execute("get_weather", {"city": "Pune"}),
            executor.execute("web_search", {"query": "test"}),
        ]

    assert all(result["ok"] for result in results)
    assert len(tool_registry.list_tools()) == 5
    assert results[0]["result"] == {"ok": True, "result": 7}
    assert results[2]["result"]["converted_value"] == 32
    assert results[3]["result"]["location"] == "Pune"
    assert results[4]["result"]["total_results"] == 1


def test_executor_rejects_unknown_tool_and_non_object_arguments() -> None:
    executor = ToolExecutor(ToolRegistry())

    unknown = executor.execute("missing", {})
    invalid = executor.execute("missing", [])

    assert unknown["error"]["code"] == "UNKNOWN_TOOL"
    assert invalid["error"]["code"] == "UNKNOWN_TOOL"

    registry = ToolRegistry()
    registry.register("double", "Double an integer.", ValueInput, double)
    assert ToolExecutor(registry).execute("double", [])["error"]["code"] == "INVALID_ARGUMENTS"


def test_executor_reports_pydantic_validation_failure() -> None:
    registry = ToolRegistry()
    registry.register("double", "Double an integer.", ValueInput, double)

    result = ToolExecutor(registry).execute("double", {"value": "3", "extra": 1})

    assert result["error"]["code"] == "VALIDATION_ERROR"
    assert result["error"]["validation_errors"]
    assert "'3'" not in str(result["error"])


def test_executor_normalizes_tool_reported_and_external_errors() -> None:
    registry = ToolRegistry()
    registry.register(
        "bad_input",
        "Return a tool error.",
        NoInput,
        lambda: error_response("INVALID_TIMEZONE", "Invalid timezone."),
    )
    registry.register(
        "external",
        "Return an external-service error.",
        NoInput,
        lambda: error_response("WEATHER_SERVICE_UNAVAILABLE", "Do not expose key."),
    )
    executor = ToolExecutor(registry)

    assert executor.execute("bad_input", {})["error"]["code"] == "TOOL_EXECUTION_ERROR"
    external = executor.execute("external", {})
    assert external["error"]["code"] == "EXTERNAL_API_ERROR"
    assert "Do not expose key" not in str(external)


def test_executor_classifies_timeout_http_and_expected_tool_failures() -> None:
    registry = ToolRegistry()
    registry.register(
        "timeout", "Raise a timeout.", NoInput,
        lambda: (_ for _ in ()).throw(TimeoutError()),
    )
    registry.register(
        "external", "Raise an HTTP error.", NoInput,
        lambda: (_ for _ in ()).throw(httpx.ConnectError("secret")),
    )
    registry.register(
        "request_timeout", "Raise an HTTP timeout.", NoInput,
        lambda: (_ for _ in ()).throw(
            HttpRequestError(kind="timeout", message="sensitive detail")
        ),
    )
    registry.register(
        "failed", "Raise a tool failure.", NoInput,
        lambda: (_ for _ in ()).throw(ToolExecutionError("internal detail")),
    )
    executor = ToolExecutor(registry)

    assert executor.execute("timeout", {})["error"]["code"] == "TIMEOUT"
    assert executor.execute("request_timeout", {})["error"]["code"] == "TIMEOUT"
    http_error = executor.execute("external", {})
    assert http_error["error"]["code"] == "EXTERNAL_API_ERROR"
    assert "secret" not in str(http_error)
    tool_error = executor.execute("failed", {})
    assert tool_error["error"]["code"] == "TOOL_EXECUTION_ERROR"
    assert "internal detail" not in str(tool_error)


def test_executor_hides_unexpected_error_details(caplog: pytest.LogCaptureFixture) -> None:
    registry = ToolRegistry()
    registry.register(
        "broken",
        "Raise an unexpected error.",
        NoInput,
        lambda: (_ for _ in ()).throw(RuntimeError("private detail")),
    )

    result = ToolExecutor(registry).execute("broken", {})

    assert result["error"]["code"] == "INTERNAL_ERROR"
    assert "private detail" not in str(result)


def test_new_tool_executes_without_changing_executor() -> None:
    registry = ToolRegistry()
    registry.register("double", "Double an integer.", ValueInput, double)

    result = ToolExecutor(registry).execute("double", {"value": 21})

    assert result == {
        "ok": True,
        "tool": "double",
        "result": {"value": 42},
    }
