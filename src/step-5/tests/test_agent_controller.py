"""Tests for iterative Step 5 Gemini function calling."""

from collections.abc import Iterable
from typing import Any
from unittest.mock import patch

import pytest
from google.genai import types

from agent.agent_controller import AgentController, ToolCallLimitExceededError
from executor import ToolExecutor
from function_calling import (
    FunctionDispatcher,
    FunctionResponseFormatter,
    GeminiResponseParser,
)
from registry.register_tools import register_tools
from registry.tool_registry import ToolRegistry
from tool_adapter import GeminiToolAdapter


class FakeModels:
    def __init__(
        self,
        responses: Iterable[types.GenerateContentResponse],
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
        return self._responses.pop(0)


class FakeGeminiClient:
    def __init__(
        self,
        responses: Iterable[types.GenerateContentResponse],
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
                ),
            )
        ]
    )


def _function_call_response(
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str,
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
                    finish_reason=types.FinishReason.STOP,
                    content=content,
                )
            ]
        ),
        content,
    )


def _multiple_function_call_response(
    calls: list[tuple[str, dict[str, Any], str]],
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
            for name, arguments, call_id in calls
        ],
    )
    return (
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    finish_reason=types.FinishReason.STOP,
                    content=content,
                )
            ]
        ),
        content,
    )


def _make_controller(
    responses: Iterable[types.GenerateContentResponse],
    *,
    max_tool_calls: int = 5,
    registry: ToolRegistry | None = None,
) -> tuple[FakeGeminiClient, FunctionDispatcher, AgentController]:
    tool_registry = registry if registry is not None else register_tools()
    client = FakeGeminiClient(responses)
    dispatcher = FunctionDispatcher(ToolExecutor(tool_registry))
    controller = AgentController(
        client=client,
        model="test-model",
        tool_adapter=GeminiToolAdapter(tool_registry),
        parser=GeminiResponseParser(),
        dispatcher=dispatcher,
        formatter=FunctionResponseFormatter(),
        max_tool_calls=max_tool_calls,
    )
    return client, dispatcher, controller


def _function_response(content: types.Content) -> types.FunctionResponse:
    assert content.parts is not None
    part = content.parts[0]
    assert part.function_response is not None
    return part.function_response


def test_text_answer_returns_without_executing_a_tool() -> None:
    client, dispatcher, controller = _make_controller(
        [_text_response("A direct answer.")],
        max_tool_calls=0,
    )

    with patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch:
        answer = controller.run("What is an agent?")

    assert answer == "A direct answer."
    dispatch.assert_not_called()
    assert len(client.models.requests) == 1
    request = client.models.requests[0]
    contents = request["contents"]
    assert isinstance(contents, list)
    assert len(contents) == 1
    assert contents[0].role == "user"
    config = request["config"]
    assert config is not None
    assert config.automatic_function_calling.disable is True


def test_one_tool_call_can_be_followed_by_final_text_at_the_limit() -> None:
    call_response, _ = _function_call_response(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
        call_id="call-1",
    )
    client, dispatcher, controller = _make_controller(
        [call_response, _text_response("The answer is 5.")],
        max_tool_calls=1,
    )

    with patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch:
        answer = controller.run("What is 2 + 3?")

    assert answer == "The answer is 5."
    dispatch.assert_called_once_with(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
    )
    assert len(client.models.requests) == 2


def test_multiple_different_calls_in_one_response_are_executed_together() -> None:
    batch, batch_content = _multiple_function_call_response(
        [
            ("calculate", {"a": 2, "b": 3, "operation": "add"}, "call-1"),
            (
                "convert_temperature",
                {"value": 0, "from_unit": "C", "to_unit": "F"},
                "call-2",
            ),
        ]
    )
    client, dispatcher, controller = _make_controller(
        [batch, _text_response("The sum is 5 and 0 C is 32 F.")]
    )

    with patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch:
        answer = controller.run("Calculate and convert.")

    assert answer == "The sum is 5 and 0 C is 32 F."
    assert dispatch.call_args_list == [
        (("calculate", {"a": 2, "b": 3, "operation": "add"}),),
        (
            (
                "convert_temperature",
                {"value": 0, "from_unit": "C", "to_unit": "F"},
            ),
        ),
    ]
    request_contents = client.models.requests[1]["contents"]
    assert isinstance(request_contents, list)
    assert request_contents[1] is batch_content
    assert len(request_contents[2].parts) == 2
    first_response = request_contents[2].parts[0].function_response
    second_response = request_contents[2].parts[1].function_response
    assert first_response is not None
    assert second_response is not None
    assert first_response.id == "call-1"
    assert second_response.id == "call-2"


def test_multiple_calls_to_same_tool_are_executed_sequentially() -> None:
    batch, _ = _multiple_function_call_response(
        [
            ("calculate", {"a": 1, "b": 2, "operation": "add"}, "call-1"),
            ("calculate", {"a": 3, "b": 4, "operation": "multiply"}, "call-2"),
        ]
    )
    client, dispatcher, controller = _make_controller(
        [batch, _text_response("Both results are ready.")]
    )

    with patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch:
        answer = controller.run("Calculate twice.")

    assert answer == "Both results are ready."
    assert dispatch.call_count == 2
    request_contents = client.models.requests[1]["contents"]
    assert isinstance(request_contents, list)
    assert len(request_contents[2].parts) == 2


def test_batch_exceeding_remaining_limit_is_rejected_before_execution() -> None:
    batch, _ = _multiple_function_call_response(
        [
            ("calculate", {"a": 1, "b": 2, "operation": "add"}, "call-1"),
            ("calculate", {"a": 3, "b": 4, "operation": "add"}, "call-2"),
        ]
    )
    client, dispatcher, controller = _make_controller(
        [batch],
        max_tool_calls=1,
    )

    with (
        patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch,
        pytest.raises(ToolCallLimitExceededError, match="limit \\(1\\)"),
    ):
        controller.run("Calculate twice.")

    dispatch.assert_not_called()
    assert len(client.models.requests) == 1


def test_two_different_tools_can_be_called_sequentially() -> None:
    calculate, _ = _function_call_response(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
        call_id="call-1",
    )
    convert, _ = _function_call_response(
        "convert_temperature",
        {"value": 0, "from_unit": "C", "to_unit": "F"},
        call_id="call-2",
    )
    _, _, controller = _make_controller(
        [calculate, convert, _text_response("The result is 32°F.")]
    )

    assert controller.run("Calculate and convert.") == "The result is 32°F."


def test_same_tool_can_be_called_repeatedly() -> None:
    first_call, _ = _function_call_response(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
        call_id="call-1",
    )
    second_call, _ = _function_call_response(
        "calculate",
        {"a": 4, "b": 5, "operation": "multiply"},
        call_id="call-2",
    )
    client, dispatcher, controller = _make_controller(
        [first_call, second_call, _text_response("Both calculations are done.")],
        max_tool_calls=2,
    )

    with patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch:
        answer = controller.run("Calculate twice.")

    assert answer == "Both calculations are done."
    assert dispatch.call_args_list == [
        (("calculate", {"a": 2, "b": 3, "operation": "add"}),),
        (("calculate", {"a": 4, "b": 5, "operation": "multiply"}),),
    ]
    assert len(client.models.requests) == 3


def test_structured_execution_failure_is_returned_to_gemini() -> None:
    failed_call, _ = _function_call_response(
        "not_registered",
        {},
        call_id="call-1",
    )
    client, _, controller = _make_controller(
        [failed_call, _text_response("That tool is unavailable.")],
    )

    assert controller.run("Use the unavailable tool.") == (
        "That tool is unavailable."
    )

    request_contents = client.models.requests[1]["contents"]
    assert isinstance(request_contents, list)
    response = _function_response(request_contents[2])
    assert response.name == "not_registered"
    assert response.id == "call-1"
    assert response.response == {
        "ok": False,
        "tool": "not_registered",
        "error": {
            "code": "UNKNOWN_TOOL",
            "message": "The requested tool is not registered.",
        },
    }


def test_tool_call_limit_raises_before_executing_an_excess_call() -> None:
    first_call, _ = _function_call_response(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
        call_id="call-1",
    )
    second_call, _ = _function_call_response(
        "calculate",
        {"a": 4, "b": 5, "operation": "add"},
        call_id="call-2",
    )
    client, dispatcher, controller = _make_controller(
        [first_call, second_call],
        max_tool_calls=1,
    )

    with (
        patch.object(dispatcher, "dispatch", wraps=dispatcher.dispatch) as dispatch,
        pytest.raises(ToolCallLimitExceededError, match="limit \\(1\\)"),
    ):
        controller.run("Calculate more than once.")

    dispatch.assert_called_once()
    assert len(client.models.requests) == 2


@pytest.mark.parametrize("user_request", ["", " ", "\n\t"])
def test_empty_user_request_is_rejected(
    user_request: str,
) -> None:
    client, _, controller = _make_controller([])

    with pytest.raises(ValueError, match="must not be empty"):
        controller.run(user_request)

    assert client.models.requests == []


def test_history_preserves_original_calls_and_response_order() -> None:
    first_call, first_content = _function_call_response(
        "calculate",
        {"a": 2, "b": 3, "operation": "add"},
        call_id="call-1",
    )
    second_call, second_content = _function_call_response(
        "convert_temperature",
        {"value": 0, "from_unit": "C", "to_unit": "F"},
        call_id="call-2",
    )
    final_answer = _text_response("Done.")
    client, _, controller = _make_controller(
        [first_call, second_call, final_answer]
    )

    assert controller.run("Do both operations.") == "Done."
    first_request = client.models.requests[0]["contents"]
    second_request = client.models.requests[1]["contents"]
    third_request = client.models.requests[2]["contents"]
    assert isinstance(first_request, list)
    assert isinstance(second_request, list)
    assert isinstance(third_request, list)
    assert [content.role for content in first_request] == ["user"]
    assert [content.role for content in second_request] == [
        "user",
        "model",
        "user",
    ]
    assert second_request[1] is first_content
    assert _function_response(second_request[2]).name == "calculate"
    assert [content.role for content in third_request] == [
        "user",
        "model",
        "user",
        "model",
        "user",
    ]
    assert third_request[1] is first_content
    assert _function_response(third_request[2]).name == "calculate"
    assert third_request[3] is second_content
    assert _function_response(third_request[4]).name == "convert_temperature"


def test_parser_supports_multiple_calls_in_one_response() -> None:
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


def test_structured_execution_failure_is_returned_within_multi_call_batch() -> None:
    batch, _ = _multiple_function_call_response(
        [
            ("not_registered", {}, "call-1"),
            ("calculate", {"a": 2, "b": 3, "operation": "add"}, "call-2"),
        ]
    )
    client, _, controller = _make_controller(
        [batch, _text_response("One tool failed, one succeeded.")]
    )

    assert controller.run("Try both tools.") == "One tool failed, one succeeded."

    request_contents = client.models.requests[1]["contents"]
    assert isinstance(request_contents, list)
    parts = request_contents[2].parts
    assert len(parts) == 2
    first_response = parts[0].function_response
    second_response = parts[1].function_response
    assert first_response is not None
    assert second_response is not None
    assert first_response.id == "call-1"
    assert first_response.response["ok"] is False
    assert second_response.id == "call-2"
    assert second_response.response["ok"] is True


def test_multiple_batches_across_sequential_responses_work() -> None:
    first_batch, first_content = _multiple_function_call_response(
        [
            ("calculate", {"a": 1, "b": 2, "operation": "add"}, "call-1"),
            ("calculate", {"a": 3, "b": 4, "operation": "add"}, "call-2"),
        ]
    )
    second_batch, second_content = _multiple_function_call_response(
        [
            (
                "convert_temperature",
                {"value": 100, "from_unit": "C", "to_unit": "F"},
                "call-3",
            ),
            ("calculate", {"a": 5, "b": 6, "operation": "multiply"}, "call-4"),
        ]
    )
    client, _, controller = _make_controller(
        [first_batch, second_batch, _text_response("All batches completed.")]
    )

    assert controller.run("Run both batches.") == "All batches completed."

    second_request = client.models.requests[1]["contents"]
    third_request = client.models.requests[2]["contents"]
    assert isinstance(second_request, list)
    assert isinstance(third_request, list)
    assert second_request[1] is first_content
    assert len(second_request[2].parts) == 2
    assert third_request[1] is first_content
    assert third_request[3] is second_content
    assert len(third_request[4].parts) == 2
