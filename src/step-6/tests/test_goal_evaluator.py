"""Tests for final objective evaluation and local outcome safeguards."""

import json

import pytest
from google.genai import errors, types

from evaluation.goal_evaluator import GoalEvaluationError, GoalEvaluator
from evaluation.schemas import GoalOutcome
from planning.schemas import ExecutionPlan, PlanStep, TaskState, TaskStatus


class FakeModels:
    def __init__(self, response: str | Exception) -> None:
        self.response = response

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        if isinstance(self.response, Exception):
            raise self.response
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=self.response)],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )


class FakeClient:
    def __init__(self, response: str | Exception) -> None:
        self.models = FakeModels(response)


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        goal="Assess the objective",
        success_criteria=["The answer includes evidence"],
        steps=[
            PlanStep(
                id="research",
                description="Research the topic",
                expected_outcome="Relevant facts",
                completion_criteria="Facts are sourced",
                dependencies=[],
            )
        ],
    )


def _state(status: TaskStatus) -> dict[str, TaskState]:
    return {
        "research": TaskState(
            task_id="research",
            status=status,
            result="Evidence collected" if status is TaskStatus.COMPLETED else None,
        )
    }


def _response(
    *,
    outcome: str = "SUCCESS",
    satisfied: list[str] | None = None,
    unsatisfied: list[str] | None = None,
    remaining: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "outcome": outcome,
            "reasoning_summary": "The evidence was compared with the objective.",
            "satisfied_criteria": (
                ["The answer includes evidence"] if satisfied is None else satisfied
            ),
            "unsatisfied_criteria": [] if unsatisfied is None else unsatisfied,
            "remaining_work": [] if remaining is None else remaining,
        }
    )


def test_evaluator_accepts_success_only_with_complete_task_and_criteria_evidence() -> None:
    evaluator = GoalEvaluator(FakeClient(_response()), "test-model")
    result = evaluator.evaluate(
        "Answer the objective",
        ["The answer includes evidence"],
        _plan(),
        _state(TaskStatus.COMPLETED),
        [],
    )

    assert result.outcome is GoalOutcome.SUCCESS
    assert result.satisfied_criteria == ["The answer includes evidence"]


def test_evaluator_rejects_success_when_a_task_is_unresolved() -> None:
    evaluator = GoalEvaluator(FakeClient(_response()), "test-model")

    with pytest.raises(GoalEvaluationError, match="tasks remain unresolved"):
        evaluator.evaluate(
            "Answer the objective",
            ["The answer includes evidence"],
            _plan(),
            _state(TaskStatus.FAILED),
            [],
        )


def test_evaluator_rejects_success_when_there_are_no_tasks() -> None:
    evaluator = GoalEvaluator(FakeClient(_response()), "test-model")

    with pytest.raises(GoalEvaluationError, match="tasks remain unresolved"):
        evaluator.evaluate(
            "Answer the objective",
            ["The answer includes evidence"],
            _plan(),
            {},
            [],
        )


def test_completed_tasks_can_still_produce_partial_goal_outcome() -> None:
    response = _response(
        outcome="PARTIAL_SUCCESS",
        satisfied=[],
        unsatisfied=["The answer includes evidence"],
        remaining=["Verify the answer against the objective."],
    )
    evaluator = GoalEvaluator(FakeClient(response), "test-model")
    result = evaluator.evaluate(
        "Answer the objective",
        ["The answer includes evidence"],
        _plan(),
        _state(TaskStatus.COMPLETED),
        [],
    )

    assert result.outcome is GoalOutcome.PARTIAL_SUCCESS
    assert result.unsatisfied_criteria == ["The answer includes evidence"]


def test_evaluator_requires_exact_coverage_of_original_criteria() -> None:
    response = _response(satisfied=[], unsatisfied=[])
    evaluator = GoalEvaluator(FakeClient(response), "test-model")

    with pytest.raises(GoalEvaluationError, match="classify every"):
        evaluator.evaluate(
            "Answer the objective",
            ["The answer includes evidence"],
            _plan(),
            _state(TaskStatus.COMPLETED),
            [],
        )


def test_evaluator_surfaces_gemini_api_failure() -> None:
    evaluator = GoalEvaluator(
        FakeClient(errors.APIError(500, {"error": {"message": "unavailable"}})),
        "test-model",
    )

    with pytest.raises(GoalEvaluationError, match="Gemini failed"):
        evaluator.evaluate(
            "Answer the objective",
            ["The answer includes evidence"],
            _plan(),
            _state(TaskStatus.COMPLETED),
            [],
        )
