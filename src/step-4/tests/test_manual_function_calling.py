"""Tests for a single manual Gemini function-calling interaction."""

from collections.abc import Iterable
from typing import Any
from unittest.mock import patch

import pytest
from google.genai import errors, types
from pydantic import BaseModel, ConfigDict

from executor import ToolExecutionError, ToolExecutor
from function_calling import (
    FunctionDispatcher,
    FunctionResponseFormatter,
    GeminiResponseError,
    GeminiResponseParser,
    ManualFunctionCallingOrchestrator,
    UnsupportedFunctionCallError,
)
from registry.register_tools import register_tools
from registry.tool_registry import ToolRegistry
from tool_adapter import GeminiToolAdapter


class FakeModels:
    def __init__(
        self,
        responses: Iterable[types.GenerateContentResponse | Exception],
    ) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: types.Content | list[types.Content],
        config: types.GenerateContentConfig | None = None,
    ) -> types.GenerateContentResponse:
        self.requests.append(
            {"model": model, "contents": contents, "config": config}
        )
        if not self._responses:
            raise AssertionError("Unexpected Gemini request.")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeGeminiClient:
    def __init__(
        self,
        responses: Iterable[types.GenerateContentResponse | Exception],
    ) -> None:
        self.models = FakeModels(responses)


def _text_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=text)],
                )
            )
        ]
    )


def _function_call_response(
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "call-1",
) -> tuple[types.GenerateContentResponse, types.Content]:
    content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    id=call_id,
                    name=name,
                    args=arguments,
                )
            )
        ],
    )
    return (
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=content,
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
        content,
    )


def _orchestrator(
    responses: Iterable[types.GenerateContentResponse | Exception],
    registry: ToolRegistry | None = None,
) -> tuple[FakeGeminiClient, ToolExecutor, ManualFunctionCallingOrchestrator]:
    tool_registry = registry if registry is not None else register_tools()
    client = FakeGeminiClient(responses)
    executor = ToolExecutor(tool_registry)
    orchestrator = ManualFunctionCallingOrchestrator(
        client=client,
        model="test-model",
        tool_adapter=GeminiToolAdapter(tool_registry),
        dispatcher=FunctionDispatcher(executor),
    )
    return client, executor, orchestrator


def _function_response(
    client: FakeGeminiClient,
) -> types.FunctionResponse:
    final_contents = client.models.requests[1]["contents"]
    assert isinstance(final_contents, list)
    response_part = final_contents[2].parts[0]
    assert response_part.function_response is not None
    return response_part.function_response


def test_text_response_returns_text_without_executing_a_tool() -> None:
    client, executor, orchestrator = _orchestrator(
        [_text_response("A direct Gemini answer.")]
    )

    with patch.object(executor, "execute", wraps=executor.execute) as execute:
        answer = orchestrator.run("What is an agent?")

    assert answer == "A direct Gemini answer."
    execute.assert_not_called()
    assert len(client.models.requests) == 1
    config = client.models.requests[0]["config"]
    assert config.automatic_function_calling.disable is True
    assert len(config.tools[0].function_declarations) == 5


def test_service_unavailable_retries_once_then_returns_text() -> None:
    client, _, orchestrator = _orchestrator(
        [
            errors.ServerError(
                503,
                {"error": {"status": "UNAVAILABLE", "message": "busy"}},
            ),
            _text_response("The service recovered."),
        ]
    )

    with patch("function_calling.orchestrator.time.sleep") as sleep:
        answer = orchestrator.run("Please answer.")

    assert answer == "The service recovered."
    assert len(client.models.requests) == 2
    sleep.assert_called_once_with(5)


def test_service_unavailable_propagates_after_one_retry() -> None:
    error = errors.ServerError(
        503,
        {"error": {"status": "UNAVAILABLE", "message": "busy"}},
    )
    client, _, orchestrator = _orchestrator([error, error])

    with (
        patch("function_calling.orchestrator.time.sleep"),
        pytest.raises(errors.ServerError, match="503 UNAVAILABLE"),
    ):
        orchestrator.run("Please answer.")

    assert len(client.models.requests) == 2


def test_calculator_call_is_dispatched_and_original_content_is_reused() -> None:
    call_response, original_content = _function_call_response(
        "calculate",
        {"a": 3, "b": 4, "operation": "add"},
    )
    client, executor, orchestrator = _orchestrator(
        [call_response, _text_response("The sum is 7.")]
    )

    with patch.object(executor, "execute", wraps=executor.execute) as execute:
        answer = orchestrator.run("What is 3 + 4?")

    execute.assert_called_once_with(
        "calculate",
        {"a": 3, "b": 4, "operation": "add"},
    )
    assert answer == "The sum is 7."
    assert len(client.models.requests) == 2
    second_contents = client.models.requests[1]["contents"]
    assert isinstance(second_contents, list)
    assert second_contents[1] is original_content
    assert second_contents[2].role == "user"
    function_response = _function_response(client)
    assert function_response.name == "calculate"
    assert function_response.id == "call-1"
    assert function_response.response == {
        "ok": True,
        "tool": "calculate",
        "result": {"ok": True, "result": 7},
    }


def test_temperature_conversion_call_returns_tool_result_to_gemini() -> None:
    call_response, _ = _function_call_response(
        "convert_temperature",
        {"value": 0, "from_unit": "C", "to_unit": "F"},
    )
    client, _, orchestrator = _orchestrator(
        [call_response, _text_response("0°C is 32°F.")]
    )

    assert orchestrator.run("Convert 0 C to F.") == "0°C is 32°F."
    function_response = _function_response(client)
    response_body = function_response.response
    assert response_body is not None
    assert response_body["ok"] is True
    assert response_body["result"]["converted_value"] == 32


@pytest.mark.parametrize(
    ("name", "arguments", "expected_code"),
    [
        ("calculate", {"a": 1}, "VALIDATION_ERROR"),
        ("not_registered", {"a": 1}, "UNKNOWN_TOOL"),
    ],
)
def test_executor_failures_are_formatted_for_gemini(
    name: str,
    arguments: dict[str, Any],
    expected_code: str,
) -> None:
    call_response, _ = _function_call_response(name, arguments)
    client, _, orchestrator = _orchestrator(
        [call_response, _text_response("The request could not be completed.")]
    )

    assert orchestrator.run("Please run this function.") == (
        "The request could not be completed."
    )
    function_response = _function_response(client)
    assert function_response.name == name
    response_body = function_response.response
    assert response_body is not None
    assert response_body["ok"] is False
    assert response_body["error"]["code"] == expected_code


def test_tool_execution_failure_is_returned_as_structured_error() -> None:
    class EmptyInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

    def fail() -> None:
        raise ToolExecutionError("internal detail")

    registry = ToolRegistry()
    registry.register("broken", "A failing tool.", EmptyInput, fail)
    call_response, _ = _function_call_response("broken", {})
    client, _, orchestrator = _orchestrator(
        [call_response, _text_response("The tool failed.")],
        registry,
    )

    assert orchestrator.run("Use the broken tool.") == "The tool failed."
    function_response = _function_response(client)
    assert function_response.response == {
        "ok": False,
        "tool": "broken",
        "error": {
            "code": "TOOL_EXECUTION_ERROR",
            "message": "The tool could not complete the requested operation.",
        },
    }
    assert "internal detail" not in str(function_response.response)


def test_response_parser_extracts_call_and_preserves_original_content() -> None:
    response, original_content = _function_call_response(
        "calculate",
        {"a": 2, "b": 5, "operation": "multiply"},
    )

    parsed = GeminiResponseParser().parse(response)

    function_call = parsed.function_call
    assert function_call is not None
    assert function_call.name == "calculate"
    assert function_call.arguments == {
        "a": 2,
        "b": 5,
        "operation": "multiply",
    }
    assert parsed.original_content is original_content


def test_function_response_formatter_uses_sdk_representation() -> None:
    part = FunctionResponseFormatter().format(
        "calculate",
        {"ok": True, "tool": "calculate", "result": 5},
        "call-2",
    )

    assert isinstance(part, types.Part)
    function_response = part.function_response
    assert function_response is not None
    assert function_response.name == "calculate"
    assert function_response.id == "call-2"
    response_body = function_response.response
    assert response_body is not None
    assert response_body["result"] == 5


def test_repeated_function_calls_are_rejected_after_one_manual_call() -> None:
    first_call, _ = _function_call_response(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
    )
    second_call, _ = _function_call_response(
        "calculate",
        {"a": 4, "b": 5, "operation": "add"},
        call_id="call-2",
    )
    _, _, orchestrator = _orchestrator([first_call, second_call])

    with pytest.raises(UnsupportedFunctionCallError, match="another function call"):
        orchestrator.run("Calculate twice.")


def test_parser_accepts_multiple_function_calls_for_shared_parsing() -> None:
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="calculate",
                                args={"a": 1, "b": 2, "operation": "add"},
                            )
                        ),
                        types.Part(
                            function_call=types.FunctionCall(
                                name="calculate",
                                args={"a": 3, "b": 4, "operation": "add"},
                            )
                        ),
                    ],
                ),
            )
        ]
    )

    parsed = GeminiResponseParser().parse(response)

    assert len(parsed.function_calls) == 2
    assert [call.name for call in parsed.function_calls] == [
        "calculate",
        "calculate",
    ]
    with pytest.raises(UnsupportedFunctionCallError, match="multiple function calls"):
        _ = parsed.function_call


def test_parser_rejects_mixed_text_and_function_call_content() -> None:
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.STOP,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="I will calculate that."),
                        types.Part(
                            function_call=types.FunctionCall(
                                name="calculate",
                                args={"a": 1, "b": 2, "operation": "add"},
                            )
                        ),
                    ],
                ),
            )
        ]
    )

    with pytest.raises(UnsupportedFunctionCallError, match="mixed text"):
        GeminiResponseParser().parse(response)


@pytest.mark.parametrize(
    "response",
    [
        types.GenerateContentResponse(candidates=[]),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    finish_reason=types.FinishReason.STOP,
                    content=None,
                )
            ]
        ),
    ],
)
def test_parser_rejects_missing_candidate_content(
    response: types.GenerateContentResponse,
) -> None:
    with pytest.raises(GeminiResponseError, match="no candidate content"):
        GeminiResponseParser().parse(response)


def test_parser_rejects_blocked_prompt() -> None:
    response = types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(
            block_reason=types.BlockedReason.SAFETY
        ),
        candidates=[],
    )

    with pytest.raises(GeminiResponseError, match="blocked the prompt"):
        GeminiResponseParser().parse(response)


def test_parser_rejects_blocked_candidate() -> None:
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.SAFETY,
                content=None,
            )
        ]
    )

    with pytest.raises(GeminiResponseError, match="blocked the candidate"):
        GeminiResponseParser().parse(response)


def test_parser_rejects_unusable_candidate() -> None:
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                finish_reason=types.FinishReason.MAX_TOKENS,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Incomplete answer")],
                ),
            )
        ]
    )

    with pytest.raises(GeminiResponseError, match="unusable candidate"):
        GeminiResponseParser().parse(response)
