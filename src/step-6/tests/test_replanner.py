"""Tests for corrective plan generation and preservation rules."""

from collections.abc import Iterable
from typing import Any

import pytest
from google.genai import errors, types

from planning.replanner import Replanner, ReplanningError
from planning.schemas import ExecutionPlan, PlanStep
from planning.validator import PlanValidationError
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


def _step(task_id: str, dependencies: list[str] | None = None) -> PlanStep:
    return PlanStep(
        id=task_id,
        description=f"Do {task_id}.",
        expected_outcome=f"Result for {task_id}.",
        completion_criteria=f"Verify {task_id}.",
        dependencies=dependencies or [],
    )


def _plan(*steps: PlanStep, goal: str = "Original goal") -> ExecutionPlan:
    return ExecutionPlan(
        goal=goal,
        success_criteria=["Criterion A", "Criterion B"],
        steps=list(steps),
    )


def _reflection() -> ReflectionResult:
    return ReflectionResult(
        success=False,
        observation_summary="The result is missing a source.",
        issue="No source was included.",
        recommended_action=RecommendedAction.REPLAN,
    )


def _run_replanner(
    response_text: str,
    current_plan: ExecutionPlan,
    completed_results: dict[str, str],
) -> tuple[ExecutionPlan, FakeModels]:
    client = FakeClient([_response(response_text)])
    result = Replanner(client, "test-model").replan(
        current_plan,
        completed_results=completed_results,
        failed_task=current_plan.steps[-1],
        reflection=_reflection(),
        execution_result="Incomplete result.",
        execution_error=None,
        execution_history=["Previous attempt was incomplete."],
    )
    return result, client.models


def test_replanner_generates_corrective_plan_with_original_goal_and_criteria() -> None:
    completed = _step("completed")
    current = _plan(completed, _step("failed"))
    revised_text = (
        '{"goal":"Original goal","success_criteria":["Criterion A","Criterion B"],'
        '"steps":[{"id":"completed","description":"Do completed.",'
        '"expected_outcome":"Result for completed.","completion_criteria":'
        '"Verify completed.","dependencies":[]},{"id":"corrective",'
        '"description":"Find and cite a source.","expected_outcome":'
        '"A sourced result.","completion_criteria":"Includes a source.",'
        '"dependencies":["completed"]}]}'
    )

    revised, requests = _run_replanner(
        revised_text,
        current,
        {"completed": "Verified earlier result."},
    )

    assert revised.goal == current.goal
    assert revised.success_criteria == current.success_criteria
    assert [step.id for step in revised.steps] == ["completed", "corrective"]
    assert requests.requests[0]["config"].response_schema is ExecutionPlan
    prompt = requests.requests[0]["contents"]
    assert "Original goal" in prompt
    assert "Criterion A" in prompt
    assert "Verified earlier result." in prompt
    assert "Previous attempt was incomplete." in prompt
    assert "Do not include runtime task statuses" in prompt


@pytest.mark.parametrize(
    ("goal", "criteria", "expected_error"),
    [
        ("Changed goal", ["Criterion A", "Criterion B"], "preserve the original goal"),
        ("Original goal", ["Changed criterion"], "preserve the original success criteria"),
    ],
)
def test_replanner_rejects_changed_objective_or_criteria(
    goal: str,
    criteria: list[str],
    expected_error: str,
) -> None:
    current = _plan(_step("failed"))
    response_text = (
        '{"goal":"'
        + goal
        + '","success_criteria":'
        + str(criteria).replace("'", '"')
        + ',"steps":[{"id":"failed","description":"Do failed.",'
        '"expected_outcome":"Result for failed.",'
        '"completion_criteria":"Verify failed.","dependencies":[]}]}'
    )
    replanner = Replanner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(ReplanningError, match=expected_error):
        replanner.replan(
            current,
            completed_results={},
            failed_task=current.steps[0],
            reflection=_reflection(),
            execution_result="Incomplete result.",
            execution_error=None,
            execution_history=[],
        )


@pytest.mark.parametrize("preserve_task", [False, True])
def test_replanner_rejects_removed_or_modified_completed_task(
    preserve_task: bool,
) -> None:
    completed = _step("completed")
    current = _plan(completed, _step("failed"))
    completed_part = (
        '{"id":"completed","description":"Changed definition.",'
        '"expected_outcome":"Result for completed.",'
        '"completion_criteria":"Verify completed.","dependencies":[]},'
        if preserve_task
        else ""
    )
    response_text = (
        '{"goal":"Original goal","success_criteria":["Criterion A","Criterion B"],'
        '"steps":['
        + completed_part
        + '{"id":"corrective","description":"Correct the result.",'
        '"expected_outcome":"A corrected result.",'
        '"completion_criteria":"Meets the original criteria.","dependencies":[]}]}'
    )
    replanner = Replanner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(ReplanningError, match="preserve completed task 'completed'"):
        replanner.replan(
            current,
            completed_results={"completed": "Completed result."},
            failed_task=current.steps[1],
            reflection=_reflection(),
            execution_result="Incomplete result.",
            execution_error=None,
            execution_history=[],
        )


def test_replanner_rejects_invalid_dependency_graph() -> None:
    current = _plan(_step("failed"))
    response_text = (
        '{"goal":"Original goal","success_criteria":["Criterion A","Criterion B"],'
        '"steps":[{"id":"first","description":"First","expected_outcome":"One",'
        '"completion_criteria":"One","dependencies":["second"]},'
        '{"id":"second","description":"Second","expected_outcome":"Two",'
        '"completion_criteria":"Two","dependencies":["first"]}]}'
    )
    replanner = Replanner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(PlanValidationError, match="Circular dependency"):
        replanner.replan(
            current,
            completed_results={},
            failed_task=current.steps[0],
            reflection=_reflection(),
            execution_result="Incomplete result.",
            execution_error=None,
            execution_history=[],
        )


@pytest.mark.parametrize("response_text", [None, "{bad json}"])
def test_replanner_surfaces_empty_and_malformed_responses(
    response_text: str | None,
) -> None:
    current = _plan(_step("failed"))
    replanner = Replanner(FakeClient([_response(response_text)]), "test-model")

    with pytest.raises(ReplanningError):
        replanner.replan(
            current,
            completed_results={},
            failed_task=current.steps[0],
            reflection=_reflection(),
            execution_result=None,
            execution_error="Execution failed.",
            execution_history=[],
        )


def test_replanner_surfaces_gemini_api_failure() -> None:
    current = _plan(_step("failed"))
    client = FakeClient(
        [errors.APIError(500, {"error": {"message": "unavailable"}})]
    )

    with pytest.raises(ReplanningError, match="Gemini failed"):
        Replanner(client, "test-model").replan(
            current,
            completed_results={},
            failed_task=current.steps[0],
            reflection=_reflection(),
            execution_result=None,
            execution_error="Execution failed.",
            execution_history=[],
        )
