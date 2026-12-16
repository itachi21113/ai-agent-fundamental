"""Tests for sequential execution, reflection, and corrective replanning."""

from collections.abc import Iterable
from typing import Any

import pytest
from google.genai import types

from execution.plan_executor import PlanExecutor
from execution.task_tracker import TaskTracker
from planning.planner import Planner
from planning.replanner import ReplanningError
from planning.schemas import ExecutionPlan, PlanStep, TaskStatus
from reflection.reflector import ReflectionError
from reflection.schemas import RecommendedAction, ReflectionResult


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


class FakeReflector:
    def __init__(self, results: Iterable[ReflectionResult | Exception]) -> None:
        self.results = iter(results)
        self.calls: list[dict[str, object]] = []
        self.tasks: list[PlanStep] = []
        self.execution_errors: list[str | None] = []

    def reflect(
        self,
        task: PlanStep,
        *,
        execution_result: str | None = None,
        execution_error: str | None = None,
    ) -> ReflectionResult:
        self.tasks.append(task)
        self.execution_errors.append(execution_error)
        self.calls.append(
            {
                "task": task,
                "execution_result": execution_result,
                "execution_error": execution_error,
            }
        )
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


class FakeReplanner:
    def __init__(self, plans: Iterable[ExecutionPlan | Exception]) -> None:
        self.plans = iter(plans)
        self.calls: list[dict[str, Any]] = []
        self.completed_results: list[dict[str, str]] = []

    def replan(
        self,
        current_plan: ExecutionPlan,
        *,
        completed_results: dict[str, str],
        failed_task: PlanStep,
        reflection: ReflectionResult,
        execution_result: str | None,
        execution_error: str | None,
        execution_history: list[str],
    ) -> ExecutionPlan:
        self.completed_results.append(completed_results)
        self.calls.append(
            {
                "current_plan": current_plan,
                "completed_results": completed_results,
                "failed_task": failed_task,
                "reflection": reflection,
                "execution_result": execution_result,
                "execution_error": execution_error,
                "execution_history": execution_history,
            }
        )
        result = next(self.plans)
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


def _plan(*steps: PlanStep) -> ExecutionPlan:
    return ExecutionPlan(
        goal="Complete the objective",
        success_criteria=["Every task has a verified result"],
        steps=list(steps),
    )


def _reflection(
    success: bool,
    action: RecommendedAction,
    issue: str | None = None,
) -> ReflectionResult:
    return ReflectionResult(
        success=success,
        observation_summary="Evidence was evaluated.",
        issue=issue,
        recommended_action=action,
    )


def test_executor_completes_only_reflected_successes_in_dependency_order() -> None:
    plan = _plan(_step("research"), _step("analyze", ["research"]), _step("independent"))
    controller = FakeAgentController(["R", "A", "I"])
    reflector = FakeReflector(
        [
            _reflection(True, RecommendedAction.CONTINUE),
            _reflection(True, RecommendedAction.CONTINUE),
            _reflection(True, RecommendedAction.CONTINUE),
        ]
    )

    summary = PlanExecutor(controller, reflector, FakeReplanner([])).execute(plan)

    assert summary.all_tasks_completed
    assert [task.id for task in reflector.tasks] == [
        "research",
        "analyze",
        "independent",
    ]
    assert "Task: Do analyze" in controller.requests[1]
    assert "R" in controller.requests[1]


def test_incomplete_result_replans_and_executes_corrective_task() -> None:
    setup = _step("setup")
    temperature = _step("temperature", ["setup"])
    summary_step = _step("summary", ["temperature"])
    original_plan = _plan(setup, temperature, summary_step)
    correction = _step("temperature_recheck", ["setup"])
    revised_plan = _plan(setup, correction, _step("summary", ["temperature_recheck"]))
    controller = FakeAgentController(["sources gathered", "pleasant", "22 C", "Suitable"])
    reflector = FakeReflector(
        [
            _reflection(True, RecommendedAction.CONTINUE),
            _reflection(False, RecommendedAction.REPLAN, "No explicit temperature."),
            _reflection(True, RecommendedAction.CONTINUE),
            _reflection(True, RecommendedAction.CONTINUE),
        ]
    )
    replanner = FakeReplanner([revised_plan])

    final = PlanExecutor(controller, reflector, replanner).execute(original_plan)

    assert final.all_tasks_completed
    assert [step.id for step in reflector.tasks] == [
        "setup",
        "temperature",
        "temperature_recheck",
        "summary",
    ]
    assert sum("Task: Do setup" in request for request in controller.requests) == 1
    assert final.task_states["setup"].result == "sources gathered"
    assert final.task_states["temperature_recheck"].result == "22 C"
    assert replanner.completed_results[0]["setup"] == "sources gathered"


def test_execution_exception_is_reflected_and_can_trigger_replanning() -> None:
    initial = _plan(_step("research"))
    replacement = _plan(_step("research_retry"))
    controller = FakeAgentController([RuntimeError("controller unavailable"), "verified"])
    reflector = FakeReflector(
        [
            _reflection(False, RecommendedAction.REPLAN, "Execution failed."),
            _reflection(True, RecommendedAction.CONTINUE),
        ]
    )

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([replacement]),
    ).execute(initial)

    assert summary.all_tasks_completed
    assert reflector.execution_errors[0] == "controller unavailable"
    assert summary.task_states["research_retry"].result == "verified"


def test_replanning_failure_ends_honestly_and_blocks_dependents() -> None:
    initial = _plan(_step("research"), _step("analyze", ["research"]))
    controller = FakeAgentController(["vague"])
    reflector = FakeReflector(
        [_reflection(False, RecommendedAction.REPLAN, "Missing evidence.")]
    )
    replanner = FakeReplanner([ReplanningError("Gemini unavailable")])

    summary = PlanExecutor(controller, reflector, replanner).execute(initial)

    assert summary.task_states["research"].status is TaskStatus.FAILED
    assert "Gemini unavailable" in (summary.task_states["research"].error or "")
    assert summary.task_states["analyze"].status is TaskStatus.BLOCKED
    assert len(controller.requests) == 1
    assert not summary.all_tasks_completed


def test_invalid_revised_plan_is_rejected_without_further_execution() -> None:
    initial = _plan(_step("first"))
    invalid_plan = _plan(_step("first", ["second"]), _step("second", ["first"]))
    controller = FakeAgentController(["incomplete"])
    reflector = FakeReflector(
        [_reflection(False, RecommendedAction.REPLAN, "Not enough evidence.")]
    )

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([invalid_plan]),
    ).execute(initial)

    assert summary.task_states["first"].status is TaskStatus.FAILED
    assert "Circular dependency" in (summary.task_states["first"].error or "")
    assert len(controller.requests) == 1
    assert not summary.all_tasks_completed


def test_dependent_task_waits_until_its_prerequisite_passes_reflection() -> None:
    initial = _plan(_step("research"), _step("dependent", ["research"]))
    revised = _plan(_step("research_retry"), _step("dependent", ["research_retry"]))
    controller = FakeAgentController(["weak evidence", "strong evidence", "use evidence"])
    reflector = FakeReflector(
        [
            _reflection(False, RecommendedAction.REPLAN, "Weak evidence."),
            _reflection(True, RecommendedAction.CONTINUE),
            _reflection(True, RecommendedAction.CONTINUE),
        ]
    )

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([revised]),
    ).execute(initial)

    assert summary.all_tasks_completed
    assert len(controller.requests) == 3
    assert "Task: Do dependent" in controller.requests[2]
    assert "strong evidence" in controller.requests[2]


def test_reflection_failure_marks_task_failed_not_completed() -> None:
    controller = FakeAgentController(["plausible result"])
    reflector = FakeReflector(
        [ReflectionError("invalid reflection response")]
    )

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([]),
    ).execute(_plan(_step("task")))

    assert summary.task_states["task"].status is TaskStatus.FAILED
    assert "Outcome reflection failed" in (summary.task_states["task"].error or "")
    assert summary.task_states["task"].result == "plausible result"
    assert not summary.all_tasks_completed


def test_replanning_limit_prevents_unbounded_corrective_cycles() -> None:
    initial = _plan(_step("task"))
    controller = FakeAgentController(["bad", "still bad"])
    reflector = FakeReflector(
        [
            _reflection(False, RecommendedAction.REPLAN, "Incomplete."),
            _reflection(False, RecommendedAction.REPLAN, "Still incomplete."),
        ]
    )

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([initial]),
        max_replanning_attempts=1,
    ).execute(initial)

    assert summary.task_states["task"].status is TaskStatus.FAILED
    assert "maximum replanning attempts (1) reached" in (
        summary.task_states["task"].error or ""
    )
    assert len(controller.requests) == 2
    assert not summary.all_tasks_completed


def test_executor_blocks_tasks_if_no_ready_task_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TaskTracker, "next_ready_task", lambda self: None)
    controller = FakeAgentController([])
    reflector = FakeReflector([])

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([]),
    ).execute(_plan(_step("first"), _step("second", ["first"])))

    assert not controller.requests
    assert all(
        state.status is TaskStatus.BLOCKED
        for state in summary.task_states.values()
    )
    assert not summary.all_tasks_completed


def test_mocked_planning_to_reflected_execution_workflow() -> None:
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
        'and temperature","dependencies":[]}]}'
    )
    plan = Planner(FakePlannerClient(generated_plan), "test-model").create_plan(
        objective
    )
    controller = FakeAgentController(["Pune is 20 C and overcast."])
    reflector = FakeReflector([_reflection(True, RecommendedAction.CONTINUE)])

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([]),
    ).execute(plan)

    assert summary.all_tasks_completed
    assert summary.task_states["weather"].result == "Pune is 20 C and overcast."
    assert "Pune" in controller.requests[0]
