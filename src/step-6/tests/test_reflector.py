"""Tests for structured, evidence-based task reflection."""

from collections.abc import Iterable
from typing import Any

import pytest
from google.genai import errors, types

from planning.schemas import PlanStep
from reflection.reflector import ReflectionError, Reflector
from reflection.schemas import RecommendedAction, ReflectionResult


class FakeModels:
    def __init__(self, responses: Iterable[Any]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses: Iterable[Any]) -> None:
        self.models = FakeModels(responses)


def _response(text: str | None) -> types.GenerateContentResponse:
    parts = [types.Part(text=text)] if text is not None else []
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )


def _task() -> PlanStep:
    return PlanStep(
        id="temperature",
        description="Find Pune's current temperature.",
        expected_outcome="A numeric temperature with its unit.",
        completion_criteria="The result states a temperature and unit.",
        dependencies=[],
    )


def test_reflector_returns_structured_success_for_sufficient_evidence() -> None:
    response_text = (
        '{"success":true,"observation_summary":"22 C is explicitly reported.",'
        '"issue":null,"recommended_action":"CONTINUE"}'
    )
    client = FakeClient([_response(response_text)])

    reflection = Reflector(client, "test-model").reflect(
        _task(),
        execution_result="Current temperature: 22 C.",
    )

    assert reflection.success
    assert reflection.recommended_action is RecommendedAction.CONTINUE
    request = client.models.requests[0]
    assert request["config"].response_schema == ReflectionResult
    assert "temperature and unit" in request["contents"]
    assert "Current temperature: 22 C." in request["contents"]


def test_reflector_recommends_replanning_for_incomplete_evidence() -> None:
    response_text = (
        '{"success":false,"observation_summary":"No numeric value was returned.",'
        '"issue":"Temperature and unit are missing.",'
        '"recommended_action":"REPLAN"}'
    )
    reflection = Reflector(
        FakeClient([_response(response_text)]),
        "test-model",
    ).reflect(_task(), execution_result="Pune has pleasant weather.")

    assert not reflection.success
    assert reflection.recommended_action is RecommendedAction.REPLAN


def test_reflector_receives_execution_errors_as_evidence() -> None:
    response_text = (
        '{"success":false,"observation_summary":"The request failed.",'
        '"issue":"Weather data was unavailable.",'
        '"recommended_action":"FAIL"}'
    )
    client = FakeClient([_response(response_text)])

    reflection = Reflector(client, "test-model").reflect(
        _task(),
        execution_error="Weather service timed out.",
    )

    assert reflection.recommended_action is RecommendedAction.FAIL
    assert "Weather service timed out." in client.models.requests[0]["contents"]


@pytest.mark.parametrize("response_text", [None, "", "{malformed"])
def test_reflector_rejects_empty_or_malformed_responses(
    response_text: str | None,
) -> None:
    reflector = Reflector(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(ReflectionError):
        reflector.reflect(_task(), execution_result="Some result.")


def test_reflector_surfaces_gemini_api_failure() -> None:
    client = FakeClient(
        [errors.APIError(500, {"error": {"message": "unavailable"}})]
    )

    with pytest.raises(ReflectionError, match="Gemini failed"):
        Reflector(client, "test-model").reflect(
            _task(),
            execution_result="Some result.",
        )


def test_reflector_rejects_success_with_replan_action() -> None:
    response_text = (
        '{"success":true,"observation_summary":"Criteria satisfied.",'
        '"recommended_action":"REPLAN"}'
    )

    with pytest.raises(ReflectionError, match="does not match"):
        Reflector(FakeClient([_response(response_text)]), "test-model").reflect(
            _task(),
            execution_result="22 C.",
        )


def test_reflector_requires_an_execution_observation() -> None:
    with pytest.raises(ValueError, match="result or error is required"):
        Reflector(FakeClient([]), "test-model").reflect(_task())
