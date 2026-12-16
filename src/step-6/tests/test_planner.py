"""Tests for structured Gemini plan generation."""

from collections.abc import Iterable
from typing import Any
from unittest.mock import patch

import pytest
from google.genai import errors, types

from planning.planner import Planner, PlanningError
from planning.schemas import ExecutionPlan


_PLAN_JSON = (
    '{"goal":"Research weather","success_criteria":["temperature identified"],'
    '"steps":[{"id":"weather","description":"Find weather",'
    '"expected_outcome":"Current conditions","completion_criteria":"Has a '
    'temperature","dependencies":[]}]}'
)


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


def _response(text: str | None) -> Any:
    return types.GenerateContentResponse(
        candidates=(
            [
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=text)] if text is not None else [],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
    )


def test_planner_returns_locally_validated_structured_plan() -> None:
    client = FakeClient([_response(_PLAN_JSON)])

    plan = Planner(client, "test-model").create_plan("Research weather in Pune.")

    assert plan.goal == "Research weather"
    assert plan.steps[0].id == "weather"
    request = client.models.requests[0]
    assert request["model"] == "test-model"
    assert isinstance(request["config"], types.GenerateContentConfig)
    assert request["config"].response_mime_type == "application/json"
    assert request["config"].response_schema == ExecutionPlan
    assert "Research weather in Pune." in request["contents"]
    assert "runtime task statuses" in request["contents"]


@pytest.mark.parametrize(
    "response_text",
    [
        "{not json}",
        '{"goal":"Missing fields"}',
    ],
)
def test_planner_rejects_malformed_or_incomplete_json(response_text: str) -> None:
    planner = Planner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(PlanningError, match="does not match"):
        planner.create_plan("An objective.")


def test_planner_rejects_runtime_status_fields() -> None:
    response_text = _PLAN_JSON.replace(
        '"id":"weather"',
        '"id":"weather","status":"COMPLETED"',
    )
    planner = Planner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(PlanningError, match="does not match"):
        planner.create_plan("An objective.")


def test_planner_surfaces_gemini_api_failures() -> None:
    api_error = errors.APIError(500, {"error": {"message": "unavailable"}})
    planner = Planner(FakeClient([api_error]), "test-model")

    with pytest.raises(PlanningError, match="Gemini failed") as raised:
        planner.create_plan("An objective.")

    assert raised.value.__cause__ is not None
    assert raised.value.__cause__.__cause__ is api_error


def test_planner_retries_once_after_gemini_service_unavailable() -> None:
    client = FakeClient(
        [
            errors.ServerError(503, {"error": {"message": "temporarily unavailable"}}),
            _response(_PLAN_JSON),
        ]
    )
    planner = Planner(client, "test-model")

    with patch("planning.structured_output.time.sleep") as sleep:
        plan = planner.create_plan("An objective.")

    assert plan.goal == "Research weather"
    assert len(client.models.requests) == 2
    sleep.assert_called_once_with(5)


@pytest.mark.parametrize("response_text", [None, "", " \n"])
def test_planner_rejects_empty_response(response_text: str | None) -> None:
    planner = Planner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(PlanningError, match="empty planning response"):
        planner.create_plan("An objective.")


def test_planner_rejects_empty_objective_without_calling_gemini() -> None:
    client = FakeClient([])

    with pytest.raises(ValueError, match="Objective must not be empty"):
        Planner(client, "test-model").create_plan("  ")

    assert client.models.requests == []
