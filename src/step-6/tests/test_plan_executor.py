"""Tests for sequential execution, reflection, and corrective replanning."""

from collections.abc import Iterable
from typing import Any

import pytest
from google.genai import types

from evaluation.goal_evaluator import GoalEvaluationError
from execution.plan_executor import PlanExecutor
from execution.config import ExecutionLimits
from execution.task_tracker import TaskTracker
from evaluation.schemas import GoalEvaluation, GoalOutcome
from observability.events import (
    ExecutionEvent,
    ExecutionEventType,
    FailureCategory,
    TerminationReason,
)
from planning.planner import Planner, PlanningError
from planning.replanner import ReplanningError
from planning.schemas import ExecutionPlan, PlanStep, TaskState, TaskStatus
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


class FailingPlanner:
    def create_plan(self, objective: str) -> ExecutionPlan:
        raise PlanningError("planning service unavailable")


class FakeGoalEvaluator:
    def __init__(self, result: GoalEvaluation | Exception | None = None) -> None:
        self.result = result
        self.calls: list[dict[str, object]] = []

    def evaluate(
        self,
        objective: str,
        success_criteria: list[str],
        final_plan: ExecutionPlan,
        task_states: dict[str, TaskState],
        execution_history: list[ExecutionEvent],
    ) -> GoalEvaluation:
        self.calls.append(
            {
                "objective": objective,
                "success_criteria": success_criteria,
                "final_plan": final_plan,
                "task_states": task_states,
                "execution_history": execution_history,
            }
        )
        if isinstance(self.result, Exception):
            raise self.result
        if self.result is not None:
            return self.result
        unresolved = [
            task_id
            for task_id, state in task_states.items()
            if state.status is not TaskStatus.COMPLETED
        ]
        success = bool(task_states) and not unresolved
        return GoalEvaluation(
            outcome=GoalOutcome.SUCCESS if success else GoalOutcome.PARTIAL_SUCCESS,
            reasoning_summary="Mocked objective evaluation.",
            satisfied_criteria=success_criteria if success else [],
            unsatisfied_criteria=[] if success else success_criteria,
            remaining_work=unresolved,
        )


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

    summary = PlanExecutor(
        controller, reflector, FakeReplanner([]), FakeGoalEvaluator()
    ).execute(plan)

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

    final = PlanExecutor(
        controller, reflector, replanner, FakeGoalEvaluator()
    ).execute(original_plan)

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
        FakeGoalEvaluator(),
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

    summary = PlanExecutor(
        controller, reflector, replanner, FakeGoalEvaluator()
    ).execute(initial)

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
        FakeGoalEvaluator(),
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
        FakeGoalEvaluator(),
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
        FakeGoalEvaluator(),
    ).execute(_plan(_step("task")))

    assert summary.task_states["task"].status is TaskStatus.FAILED
    assert "Outcome reflection failed" in (summary.task_states["task"].error or "")
    assert summary.task_states["task"].result == "plausible result"
    assert not summary.all_tasks_completed


def test_replanning_limit_prevents_unbounded_corrective_cycles() -> None:
    initial = _plan(_step("task"), _step("independent"))
    controller = FakeAgentController(["bad", "still bad", "independent result"])
    reflector = FakeReflector(
        [
            _reflection(False, RecommendedAction.REPLAN, "Incomplete."),
            _reflection(False, RecommendedAction.REPLAN, "Still incomplete."),
            _reflection(True, RecommendedAction.CONTINUE),
        ]
    )

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([initial]),
        FakeGoalEvaluator(),
        limits=ExecutionLimits(max_replanning_attempts=1),
    ).execute(initial)

    assert summary.task_states["task"].status is TaskStatus.FAILED
    assert "maximum replanning attempts (1) reached" in (
        summary.task_states["task"].error or ""
    )
    assert summary.task_states["independent"].status is TaskStatus.COMPLETED
    assert len(controller.requests) == 3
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
        FakeGoalEvaluator(),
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
    controller = FakeAgentController(["Pune is 20 C and overcast."])
    reflector = FakeReflector([_reflection(True, RecommendedAction.CONTINUE)])

    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([]),
        FakeGoalEvaluator(),
        planner=Planner(FakePlannerClient(generated_plan), "test-model"),
    ).run(objective)

    assert summary.all_tasks_completed
    assert summary.task_states["weather"].result == "Pune is 20 C and overcast."
    assert "Pune" in controller.requests[0]
    assert summary.outcome is GoalOutcome.SUCCESS
    assert summary.termination_reason is TerminationReason.GOAL_EVALUATED


def test_completed_tasks_do_not_override_unsuccessful_goal_evaluation() -> None:
    plan = _plan(_step("task"))
    evaluator = FakeGoalEvaluator(
        GoalEvaluation(
            outcome=GoalOutcome.PARTIAL_SUCCESS,
            reasoning_summary="The task completed, but the objective is not fully met.",
            satisfied_criteria=[],
            unsatisfied_criteria=plan.success_criteria,
            remaining_work=["Verify the objective's outcome."],
        )
    )
    summary = PlanExecutor(
        FakeAgentController(["task result"]),
        FakeReflector([_reflection(True, RecommendedAction.CONTINUE)]),
        FakeReplanner([]),
        evaluator,
    ).execute(plan)

    assert summary.all_tasks_completed
    assert summary.outcome is GoalOutcome.PARTIAL_SUCCESS
    assert summary.goal_evaluation is not None
    assert summary.termination_reason is TerminationReason.GOAL_EVALUATED


def test_execution_events_capture_the_complete_success_lifecycle() -> None:
    summary = PlanExecutor(
        FakeAgentController(["verified"]),
        FakeReflector([_reflection(True, RecommendedAction.CONTINUE)]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
    ).execute(_plan(_step("task")))

    event_types = [event.event_type for event in summary.execution_history]
    assert event_types == [
        ExecutionEventType.EXECUTION_STARTED,
        ExecutionEventType.PLAN_CREATED,
        ExecutionEventType.PLAN_VALIDATED,
        ExecutionEventType.TASK_STARTED,
        ExecutionEventType.TASK_EXECUTED,
        ExecutionEventType.TASK_REFLECTED,
        ExecutionEventType.TASK_COMPLETED,
        ExecutionEventType.GOAL_EVALUATED,
        ExecutionEventType.EXECUTION_TERMINATED,
    ]
    assert {event.execution_id for event in summary.execution_history} == {
        summary.execution_id
    }


def test_goal_evaluation_failure_is_recorded_and_reported() -> None:
    summary = PlanExecutor(
        FakeAgentController(["verified"]),
        FakeReflector([_reflection(True, RecommendedAction.CONTINUE)]),
        FakeReplanner([]),
        FakeGoalEvaluator(GoalEvaluationError("Gemini returned invalid evaluation.")),
    ).execute(_plan(_step("task")))

    assert summary.outcome is GoalOutcome.FAILURE
    assert summary.goal_evaluation is None
    assert summary.termination_reason is TerminationReason.GOAL_EVALUATION_FAILED
    assert summary.failure_category is FailureCategory.GOAL_EVALUATION_FAILURE
    assert any(
        event.event_type is ExecutionEventType.GOAL_EVALUATION_FAILED
        for event in summary.execution_history
    )


def test_task_attempt_limit_prevents_unbounded_retries() -> None:
    initial = _plan(
        _step("task"),
        _step("dependent", ["task"]),
        _step("independent"),
    )
    controller = FakeAgentController(["incomplete", "independent result"])
    reflector = FakeReflector(
        [
            _reflection(False, RecommendedAction.REPLAN, "Incomplete."),
            _reflection(True, RecommendedAction.CONTINUE),
        ]
    )
    summary = PlanExecutor(
        controller,
        reflector,
        FakeReplanner([initial]),
        FakeGoalEvaluator(),
        limits=ExecutionLimits(max_task_attempts=1),
    ).execute(initial)

    assert len(controller.requests) == 2
    assert summary.task_states["task"].attempt_count == 1
    assert summary.task_states["task"].status is TaskStatus.FAILED
    assert summary.task_states["dependent"].status is TaskStatus.BLOCKED
    assert summary.task_states["independent"].status is TaskStatus.COMPLETED
    assert summary.termination_reason is TerminationReason.EXECUTION_LIMIT_REACHED
    assert summary.failure_category is FailureCategory.EXECUTION_LIMIT_EXCEEDED


def test_reflection_cycle_limit_blocks_unstarted_tasks() -> None:
    controller = FakeAgentController(["first"])
    summary = PlanExecutor(
        controller,
        FakeReflector([_reflection(True, RecommendedAction.CONTINUE)]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
        limits=ExecutionLimits(max_reflection_cycles=1),
    ).execute(_plan(_step("first"), _step("second")))

    assert len(controller.requests) == 1
    assert summary.task_states["first"].status is TaskStatus.COMPLETED
    assert summary.task_states["second"].status is TaskStatus.BLOCKED
    assert summary.termination_reason is TerminationReason.EXECUTION_LIMIT_REACHED


def test_duration_limit_stops_before_starting_a_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamps = iter([10.0, 12.0, 13.0])
    monkeypatch.setattr(
        "execution.plan_executor.time.monotonic",
        lambda: next(timestamps),
    )
    controller = FakeAgentController([])
    summary = PlanExecutor(
        controller,
        FakeReflector([]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
        limits=ExecutionLimits(max_execution_duration_seconds=1.0),
    ).execute(_plan(_step("task")))

    assert controller.requests == []
    assert summary.task_states["task"].status is TaskStatus.BLOCKED
    assert summary.termination_reason is TerminationReason.EXECUTION_LIMIT_REACHED


def test_duration_limit_is_checked_after_corrective_replanning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamps = iter([10.0, 10.1, 10.2, 10.3, 12.0, 13.0])
    monkeypatch.setattr(
        "execution.plan_executor.time.monotonic",
        lambda: next(timestamps),
    )
    initial = _plan(_step("task"), _step("dependent", ["task"]))
    summary = PlanExecutor(
        FakeAgentController(["incomplete"]),
        FakeReflector([_reflection(False, RecommendedAction.REPLAN, "Incomplete.")]),
        FakeReplanner([_plan(_step("task"), _step("dependent", ["task"]))]),
        FakeGoalEvaluator(),
        limits=ExecutionLimits(max_execution_duration_seconds=1.0),
    ).execute(initial)

    assert summary.task_states["task"].status is TaskStatus.FAILED
    assert summary.task_states["dependent"].status is TaskStatus.BLOCKED
    assert summary.termination_reason is TerminationReason.EXECUTION_LIMIT_REACHED


def test_initial_planning_failure_returns_structured_summary() -> None:
    summary = PlanExecutor(
        FakeAgentController([]),
        FakeReflector([]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
        planner=FailingPlanner(),
    ).run("A valid objective")

    assert summary.outcome is GoalOutcome.FAILURE
    assert summary.termination_reason is TerminationReason.INITIAL_PLANNING_FAILED
    assert summary.failure_category is FailureCategory.MODEL_API_FAILURE
    assert any(
        event.event_type is ExecutionEventType.PLANNING_FAILED
        for event in summary.execution_history
    )


def test_empty_objective_is_rejected_without_planning() -> None:
    planner = FailingPlanner()
    summary = PlanExecutor(
        FakeAgentController([]),
        FakeReflector([]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
        planner=planner,
    ).run("  ")

    assert summary.termination_reason is TerminationReason.INVALID_OBJECTIVE
    assert summary.failure_category is FailureCategory.INVALID_OBJECTIVE
    assert not any(
        event.event_type is ExecutionEventType.PLANNING_FAILED
        for event in summary.execution_history
    )


def test_internal_executor_error_fails_running_and_blocks_pending_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_before_controller(
        _plan: ExecutionPlan,
        _step: PlanStep,
        _tracker: TaskTracker,
    ) -> str:
        raise RuntimeError("request construction failed")

    monkeypatch.setattr(
        PlanExecutor,
        "_build_task_request",
        staticmethod(fail_before_controller),
    )
    summary = PlanExecutor(
        FakeAgentController([]),
        FakeReflector([]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
    ).execute(_plan(_step("first"), _step("dependent", ["first"])))

    assert summary.task_states["first"].status is TaskStatus.FAILED
    assert summary.task_states["dependent"].status is TaskStatus.BLOCKED
    assert summary.termination_reason is TerminationReason.INTERNAL_ERROR
    assert summary.failure_category is FailureCategory.INTERNAL_APPLICATION_ERROR
    assert any(
        event.event_type is ExecutionEventType.INTERNAL_ERROR
        for event in summary.execution_history
    )


def test_initial_plan_validation_failure_returns_failure_summary() -> None:
    invalid = _plan(_step("task", ["missing"]))
    summary = PlanExecutor(
        FakeAgentController([]),
        FakeReflector([]),
        FakeReplanner([]),
        FakeGoalEvaluator(),
    ).execute(invalid)

    assert summary.task_states == {}
    assert summary.outcome is GoalOutcome.FAILURE
    assert summary.termination_reason is TerminationReason.INITIAL_PLAN_INVALID
    assert summary.failure_category is FailureCategory.PLAN_VALIDATION_FAILURE
