"""Tests for sequential dependency-aware execution through Step 5."""

from collections.abc import Iterable

import pytest
from google.genai import types

from execution.plan_executor import PlanExecutor
from execution.task_tracker import TaskTracker
from planning.planner import Planner
from planning.schemas import ExecutionPlan, PlanStep, TaskStatus


class FakeAgentController:
    def __init__(self, results: Iterable[str | Exception]) -> None:
        self.results = iter(results)
        self.requests: list[str] = []

    def run(self, user_request: str) -> str:
        self.requests.append(user_request)
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


class FakePlannerModels:
    def __init__(self, response_text: str) -> None:
        self._response_text = response_text

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model",
                        parts=[types.Part(text=self._response_text)],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )


class FakePlannerClient:
    def __init__(self, response_text: str) -> None:
        self.models = FakePlannerModels(response_text)


def _step(task_id: str, dependencies: list[str] | None = None) -> PlanStep:
    return PlanStep(
        id=task_id,
        description=f"Do {task_id}",
        expected_outcome=f"Outcome for {task_id}",
        completion_criteria=f"Confirm {task_id}",
        dependencies=dependencies or [],
    )


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        goal="Complete the objective",
        success_criteria=["Every task has a result"],
        steps=[
            _step("research"),
            _step("analyze", ["research"]),
            _step("independent"),
        ],
    )


def test_executor_runs_tasks_sequentially_in_dependency_order() -> None:
    controller = FakeAgentController(
        ["Research result", "Analysis result", "Independent result"]
    )

    summary = PlanExecutor(controller).execute(_plan())

    assert [state.status for state in summary.task_states.values()] == [
        TaskStatus.COMPLETED,
        TaskStatus.COMPLETED,
        TaskStatus.COMPLETED,
    ]
    assert summary.all_tasks_completed
    assert summary.task_states["research"].result == "Research result"
    assert summary.task_states["analyze"].result == "Analysis result"
    assert "Task: Do research" in controller.requests[0]
    assert "Task: Do analyze" in controller.requests[1]
    assert "Task: Do independent" in controller.requests[2]
    assert "Research result" in controller.requests[1]


def test_executor_marks_failure_and_blocks_dependent_tasks() -> None:
    controller = FakeAgentController([RuntimeError("controller failed"), "Other"])

    summary = PlanExecutor(controller).execute(_plan())

    assert summary.task_states["research"].status is TaskStatus.FAILED
    assert summary.task_states["research"].error == "controller failed"
    assert summary.task_states["analyze"].status is TaskStatus.BLOCKED
    assert summary.task_states["independent"].status is TaskStatus.COMPLETED
    assert not summary.all_tasks_completed
    assert len(controller.requests) == 2


def test_executor_completes_all_tasks_and_preserves_results() -> None:
    controller = FakeAgentController(["R", "A", "I"])

    summary = PlanExecutor(controller).execute(_plan())

    assert summary.task_states["research"].result == "R"
    assert summary.task_states["analyze"].result == "A"
    assert summary.task_states["independent"].result == "I"
    assert summary.goal == "Complete the objective"


def test_executor_blocks_pending_tasks_if_no_ready_task_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TaskTracker, "next_ready_task", lambda self: None)
    controller = FakeAgentController([])

    summary = PlanExecutor(controller).execute(_plan())

    assert not controller.requests
    assert all(
        state.status is TaskStatus.BLOCKED
        for state in summary.task_states.values()
    )


def test_mocked_planning_to_execution_workflow() -> None:
    objective = (
        "Research the weather conditions in Pune, identify the temperature, "
        "and explain whether the conditions are suitable for outdoor exercise."
    )
    generated_plan = (
        '{"goal":"Assess Pune weather for exercise",'
        '"success_criteria":["Temperature and suitability are explained"],'
        '"steps":[{"id":"weather","description":"Research Pune weather and '
        'identify the temperature","expected_outcome":"Current conditions '
        'and temperature","completion_criteria":"Includes current conditions '
        'and temperature","dependencies":[]},{"id":"assessment",'
        '"description":"Explain suitability for outdoor exercise",'
        '"expected_outcome":"An exercise suitability assessment",'
        '"completion_criteria":"Uses the weather findings","dependencies":'
        '["weather"]}]}'
    )
    client = FakePlannerClient(generated_plan)
    controller = FakeAgentController(
        ["Pune weather is warm.", "Outdoor exercise is suitable with care."]
    )

    plan = Planner(client, "test-model").create_plan(objective)
    summary = PlanExecutor(controller).execute(plan)

    assert plan.goal == "Assess Pune weather for exercise"
    assert summary.all_tasks_completed
    assert summary.task_states["weather"].result == "Pune weather is warm."
    assert summary.task_states["assessment"].result == (
        "Outdoor exercise is suitable with care."
    )
    assert "Pune" in controller.requests[0]
    assert "Pune weather is warm." in controller.requests[1]
