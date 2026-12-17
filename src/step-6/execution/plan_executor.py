"""Coordinate planning, bounded execution, reflection, and final evaluation."""

from __future__ import annotations

import time
from typing import Protocol

from evaluation.goal_evaluator import GoalEvaluationError
from evaluation.schemas import GoalEvaluation, GoalOutcome
from observability.events import (
    ExecutionEvent,
    ExecutionEventType,
    ExecutionRecorder,
    FailureCategory,
    TerminationReason,
)
from planning.planner import PlanningError
from planning.replanner import ReplanningError
from planning.schemas import ExecutionPlan, PlanStep, TaskState, TaskStatus
from planning.structured_output import StructuredOutputError
from planning.validator import PlanValidationError, PlanValidator
from reflection.reflector import ReflectionError
from reflection.schemas import RecommendedAction, ReflectionResult

from .config import ExecutionLimits
from .schemas import ExecutionSummary
from .state_manager import ExecutionStateManager, StateReconciliationError
from .task_tracker import TaskTracker


class AgentRunner(Protocol):
    """The public Step 5 interface required for one delegated task."""

    def run(self, user_request: str) -> str: ...


class OutcomeReflector(Protocol):
    """Evaluate one task outcome without changing execution state."""

    def reflect(
        self,
        task: PlanStep,
        *,
        execution_result: str | None = None,
        execution_error: str | None = None,
    ) -> ReflectionResult: ...


class PlanReplanner(Protocol):
    """Propose a revised plan using the latest task outcome."""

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
    ) -> ExecutionPlan: ...


class PlanGenerator(Protocol):
    """Generate an initial validated plan for an objective."""

    def create_plan(self, objective: str) -> ExecutionPlan: ...


class GoalEvaluatorRunner(Protocol):
    """Evaluate objective-level success from final task evidence."""

    def evaluate(
        self,
        objective: str,
        success_criteria: list[str],
        final_plan: ExecutionPlan,
        task_states: dict[str, TaskState],
        execution_history: list[ExecutionEvent],
    ) -> GoalEvaluation: ...


class PlanExecutor:
    """Own the objective-to-summary lifecycle while delegating tasks to Step 5."""

    def __init__(
        self,
        agent_controller: AgentRunner,
        reflector: OutcomeReflector,
        replanner: PlanReplanner,
        goal_evaluator: GoalEvaluatorRunner,
        *,
        planner: PlanGenerator | None = None,
        limits: ExecutionLimits | None = None,
    ) -> None:
        self._agent_controller = agent_controller
        self._reflector = reflector
        self._replanner = replanner
        self._goal_evaluator = goal_evaluator
        self._planner = planner
        self._limits = limits or ExecutionLimits()

    def run(self, objective: str) -> ExecutionSummary:
        """Plan and execute an objective, returning an observable final summary."""
        recorder = ExecutionRecorder()
        started_at = time.monotonic()
        recorder.record(
            ExecutionEventType.EXECUTION_STARTED,
            "Objective execution started.",
        )
        if not objective.strip():
            return self._finish_without_tracker(
                recorder,
                objective,
                TerminationReason.INVALID_OBJECTIVE,
                "The objective must not be empty.",
                FailureCategory.INVALID_OBJECTIVE,
            )
        if self._planner is None:
            recorder.record(
                ExecutionEventType.PLANNING_FAILED,
                "No Planner is configured for objective execution.",
                failure_category=FailureCategory.INTERNAL_APPLICATION_ERROR,
            )
            return self._finish_without_tracker(
                recorder,
                objective,
                TerminationReason.INITIAL_PLANNING_FAILED,
                "No Planner is configured.",
                FailureCategory.INTERNAL_APPLICATION_ERROR,
            )
        if self._duration_expired(started_at):
            self._record_duration_limit(recorder)
            return self._finish_without_tracker(
                recorder,
                objective,
                TerminationReason.EXECUTION_LIMIT_REACHED,
                "The execution duration limit was reached before planning.",
                FailureCategory.EXECUTION_LIMIT_EXCEEDED,
            )

        try:
            plan = self._planner.create_plan(objective)
        except Exception as exc:
            fallback = (
                FailureCategory.MODEL_API_FAILURE
                if isinstance(exc, PlanningError)
                else FailureCategory.INTERNAL_APPLICATION_ERROR
            )
            category = self._failure_category(
                exc, fallback
            )
            recorder.record(
                ExecutionEventType.PLANNING_FAILED,
                "Initial plan generation failed.",
                failure_category=category,
                error=self._error_text(exc),
            )
            return self._finish_without_tracker(
                recorder,
                objective,
                TerminationReason.INITIAL_PLANNING_FAILED,
                f"Initial planning failed: {self._error_text(exc)}",
                category,
            )

        recorder.record(
            ExecutionEventType.PLAN_CREATED,
            "Planner generated an execution plan.",
        )
        return self._execute_plan(plan, objective, recorder, started_at)

    def execute(
        self,
        plan: ExecutionPlan,
        *,
        objective: str | None = None,
    ) -> ExecutionSummary:
        """Execute a supplied plan; ``run`` is preferred for the full lifecycle."""
        recorder = ExecutionRecorder()
        started_at = time.monotonic()
        original_objective = plan.goal if objective is None else objective
        recorder.record(
            ExecutionEventType.EXECUTION_STARTED,
            "Execution of a supplied plan started.",
        )
        if not original_objective.strip():
            return self._finish_without_tracker(
                recorder,
                original_objective,
                TerminationReason.INVALID_OBJECTIVE,
                "The objective must not be empty.",
                FailureCategory.INVALID_OBJECTIVE,
                plan=plan,
            )
        recorder.record(
            ExecutionEventType.PLAN_CREATED,
            "A caller-supplied execution plan was received.",
        )
        return self._execute_plan(plan, original_objective, recorder, started_at)

    def _execute_plan(
        self,
        plan: ExecutionPlan,
        objective: str,
        recorder: ExecutionRecorder,
        started_at: float,
    ) -> ExecutionSummary:
        try:
            PlanValidator().validate(plan)
            state_manager = ExecutionStateManager(plan)
        except PlanValidationError as exc:
            recorder.record(
                ExecutionEventType.PLAN_VALIDATION_FAILED,
                "The initial execution plan failed validation.",
                failure_category=FailureCategory.PLAN_VALIDATION_FAILURE,
                error=str(exc),
            )
            return self._finish_without_tracker(
                recorder,
                objective,
                TerminationReason.INITIAL_PLAN_INVALID,
                f"Initial plan validation failed: {exc}",
                FailureCategory.PLAN_VALIDATION_FAILURE,
                plan=plan,
            )
        except Exception as exc:
            recorder.record(
                ExecutionEventType.INTERNAL_ERROR,
                "An internal error occurred while initializing execution state.",
                failure_category=FailureCategory.INTERNAL_APPLICATION_ERROR,
                error=self._error_text(exc),
            )
            return self._finish_without_tracker(
                recorder,
                objective,
                TerminationReason.INTERNAL_ERROR,
                f"Execution state initialization failed: {self._error_text(exc)}",
                FailureCategory.INTERNAL_APPLICATION_ERROR,
                plan=plan,
            )

        tracker = state_manager.task_tracker
        recorder.record(
            ExecutionEventType.PLAN_VALIDATED,
            "The execution plan passed deterministic validation.",
        )
        termination_reason: TerminationReason | None = None
        termination_message: str | None = None
        failure_category: FailureCategory | None = None

        try:
            (
                termination_reason,
                termination_message,
                failure_category,
            ) = self._execute_tasks(
                state_manager,
                recorder,
                started_at,
            )
        except Exception as exc:
            error = self._error_text(exc)
            recorder.record(
                ExecutionEventType.INTERNAL_ERROR,
                "An unexpected internal error stopped execution.",
                failure_category=FailureCategory.INTERNAL_APPLICATION_ERROR,
                error=error,
            )
            for task_id in tracker.fail_running_tasks(
                f"Execution stopped after an internal error: {error}"
            ):
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because execution encountered an internal error.",
                    task_id=task_id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.INTERNAL_APPLICATION_ERROR,
                    error=error,
                )
            self._block_pending(
                tracker,
                recorder,
                "Execution stopped after an internal error.",
            )
            termination_reason = TerminationReason.INTERNAL_ERROR
            termination_message = f"Execution stopped after an internal error: {error}"
            failure_category = FailureCategory.INTERNAL_APPLICATION_ERROR

        return self._finish(
            recorder,
            objective,
            state_manager.active_plan,
            tracker,
            started_at,
            termination_reason,
            termination_message,
            failure_category,
        )

    def _execute_tasks(
        self,
        state_manager: ExecutionStateManager,
        recorder: ExecutionRecorder,
        started_at: float,
    ) -> tuple[
        TerminationReason | None,
        str | None,
        FailureCategory | None,
    ]:
        tracker = state_manager.task_tracker
        execution_history: list[str] = []
        replanning_attempts = 0
        reflection_cycles = 0
        limit_message: str | None = None

        while tracker.has_pending_tasks:
            if self._duration_expired(started_at):
                self._record_duration_limit(recorder)
                self._block_pending(
                    tracker,
                    recorder,
                    "Execution duration limit reached before the task could start.",
                )
                return (
                    TerminationReason.EXECUTION_LIMIT_REACHED,
                    "Execution duration limit reached.",
                    FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                )

            step = tracker.next_ready_task()
            if step is None:
                before = tracker.states
                while tracker.block_tasks_with_failed_dependencies():
                    pass
                after = tracker.states
                self._record_newly_blocked(before, after, recorder)
                if tracker.has_pending_tasks:
                    self._block_pending(
                        tracker,
                        recorder,
                        "No executable task remains; dependencies cannot be satisfied.",
                    )
                    return (
                        TerminationReason.EXECUTION_LIMIT_REACHED
                        if limit_message is not None
                        else TerminationReason.NO_EXECUTABLE_TASKS,
                        limit_message or "Pending tasks could not become executable.",
                        (
                            FailureCategory.EXECUTION_LIMIT_EXCEEDED
                            if limit_message is not None
                            else None
                        ),
                    )
                break

            state = tracker.get_state(step.id)
            if state.attempt_count >= self._limits.max_task_attempts:
                error = (
                    f"Task attempt limit ({self._limits.max_task_attempts}) reached."
                )
                tracker.fail_pending_task(step.id, error)
                recorder.record(
                    ExecutionEventType.EXECUTION_LIMIT_REACHED,
                    error,
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task was not retried because its attempt limit was reached.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                limit_message = limit_message or error
                continue

            if reflection_cycles >= self._limits.max_reflection_cycles:
                error = (
                    "Reflection cycle limit "
                    f"({self._limits.max_reflection_cycles}) reached."
                )
                self._record_cycle_limit(recorder, error)
                self._block_pending(tracker, recorder, error)
                return (
                    TerminationReason.EXECUTION_LIMIT_REACHED,
                    error,
                    FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                )

            active_plan = state_manager.active_plan
            tracker.start_task(step.id)
            recorder.record(
                ExecutionEventType.TASK_STARTED,
                f"Task attempt {tracker.get_state(step.id).attempt_count} started.",
                task_id=step.id,
                status=TaskStatus.RUNNING,
            )
            request = self._build_task_request(active_plan, step, tracker)
            execution_result: str | None = None
            execution_error: str | None = None
            try:
                execution_result = self._agent_controller.run(request)
            except Exception as exc:
                execution_error = self._error_text(exc)

            recorder.record(
                ExecutionEventType.TASK_EXECUTED,
                "Step 5 task execution returned."
                if execution_error is None
                else "Step 5 task execution raised an exception.",
                task_id=step.id,
                status=TaskStatus.RUNNING,
                failure_category=(
                    None
                    if execution_error is None
                    else FailureCategory.TASK_EXECUTION_FAILURE
                ),
                error=execution_error,
            )

            if self._duration_expired(started_at):
                error = "Execution duration limit reached during task execution."
                tracker.fail_task(step.id, error, execution_result)
                recorder.record(
                    ExecutionEventType.EXECUTION_LIMIT_REACHED,
                    error,
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task could not proceed to outcome reflection before the deadline.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                self._block_pending(tracker, recorder, error)
                return (
                    TerminationReason.EXECUTION_LIMIT_REACHED,
                    error,
                    FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                )

            reflection_cycles += 1
            try:
                reflection = self._reflector.reflect(
                    step,
                    execution_result=execution_result,
                    execution_error=execution_error,
                )
            except ReflectionError as exc:
                failure = f"Outcome reflection failed: {exc}"
                if execution_error is not None:
                    failure += f"; execution error: {execution_error}"
                tracker.fail_task(step.id, failure, execution_result)
                category = self._failure_category(
                    exc, FailureCategory.INVALID_STRUCTURED_RESPONSE
                )
                recorder.record(
                    ExecutionEventType.REFLECTION_FAILED,
                    "Task outcome reflection failed.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=category,
                    error=str(exc),
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because its outcome could not be reflected.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=category,
                    error=failure,
                )
                execution_history.append(
                    self._format_attempt(
                        step.id, execution_result, execution_error, failure
                    )
                )
                continue

            recorder.record(
                ExecutionEventType.TASK_REFLECTED,
                reflection.observation_summary,
                task_id=step.id,
                status=TaskStatus.RUNNING,
                failure_category=(
                    None
                    if reflection.success
                    else FailureCategory.INCOMPLETE_TASK_OUTCOME
                ),
            )

            if reflection.success and execution_error is None:
                tracker.complete_task(
                    step.id,
                    execution_result if execution_result is not None else "",
                )
                recorder.record(
                    ExecutionEventType.TASK_COMPLETED,
                    "Task outcome was accepted as complete.",
                    task_id=step.id,
                    status=TaskStatus.COMPLETED,
                )
                execution_history.append(
                    self._format_attempt(
                        step.id,
                        execution_result,
                        execution_error,
                        reflection.observation_summary,
                    )
                )
                continue

            failure = reflection.issue or reflection.observation_summary
            if execution_error is not None and reflection.success:
                failure = (
                    "Reflection reported success despite an execution error: "
                    f"{execution_error}"
                )
            elif execution_error is not None:
                failure += f"; execution error: {execution_error}"

            if reflection.recommended_action is not RecommendedAction.REPLAN:
                tracker.fail_task(step.id, failure, execution_result)
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task outcome was not accepted and no replan was requested.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=(
                        FailureCategory.TASK_EXECUTION_FAILURE
                        if execution_error is not None
                        else FailureCategory.INCOMPLETE_TASK_OUTCOME
                    ),
                    error=failure,
                )
                execution_history.append(
                    self._format_attempt(
                        step.id, execution_result, execution_error, failure
                    )
                )
                continue

            if replanning_attempts >= self._limits.max_replanning_attempts:
                error = (
                    f"{failure}; maximum replanning attempts "
                    f"({self._limits.max_replanning_attempts}) reached."
                )
                tracker.fail_task(step.id, error, execution_result)
                recorder.record(
                    ExecutionEventType.EXECUTION_LIMIT_REACHED,
                    "Corrective replanning was not attempted because its limit was reached.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed after the replanning limit was reached.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                limit_message = limit_message or error
                execution_history.append(
                    self._format_attempt(
                        step.id, execution_result, execution_error, error
                    )
                )
                continue

            if self._duration_expired(started_at):
                error = "Execution duration limit reached before corrective replanning."
                tracker.fail_task(step.id, error, execution_result)
                recorder.record(
                    ExecutionEventType.EXECUTION_LIMIT_REACHED,
                    error,
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because replanning could not start before the deadline.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                self._block_pending(tracker, recorder, error)
                return (
                    TerminationReason.EXECUTION_LIMIT_REACHED,
                    error,
                    FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                )

            current_attempt = self._format_attempt(
                step.id,
                execution_result,
                execution_error,
                reflection.observation_summary,
            )
            recorder.record(
                ExecutionEventType.REPLAN_REQUESTED,
                "Corrective replanning was requested for an incomplete task outcome.",
                task_id=step.id,
                status=TaskStatus.RUNNING,
                failure_category=FailureCategory.INCOMPLETE_TASK_OUTCOME,
            )
            replanning_attempts += 1
            try:
                revised_plan = self._replanner.replan(
                    active_plan,
                    completed_results=self._completed_results(tracker),
                    failed_task=step,
                    reflection=reflection,
                    execution_result=execution_result,
                    execution_error=execution_error,
                    execution_history=[*execution_history, current_attempt],
                )
            except ReplanningError as exc:
                error = f"{failure}; recovery failed: {exc}"
                tracker.fail_task(step.id, error, execution_result)
                category = self._failure_category(
                    exc, FailureCategory.MODEL_API_FAILURE
                )
                recorder.record(
                    ExecutionEventType.REPLANNING_FAILED,
                    "Corrective plan generation failed.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=category,
                    error=str(exc),
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because corrective replanning failed.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=category,
                    error=error,
                )
                self._block_pending(
                    tracker,
                    recorder,
                    "Execution stopped because corrective replanning failed.",
                )
                execution_history.append(current_attempt)
                return (
                    TerminationReason.REPLANNING_FAILED,
                    error,
                    category,
                )

            if self._duration_expired(started_at):
                error = "Execution duration limit reached during corrective replanning."
                tracker.fail_task(step.id, error, execution_result)
                recorder.record(
                    ExecutionEventType.EXECUTION_LIMIT_REACHED,
                    error,
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because corrective replanning exceeded the deadline.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                    error=error,
                )
                self._block_pending(tracker, recorder, error)
                return (
                    TerminationReason.EXECUTION_LIMIT_REACHED,
                    error,
                    FailureCategory.EXECUTION_LIMIT_EXCEEDED,
                )

            try:
                PlanValidator().validate(revised_plan)
            except PlanValidationError as exc:
                error = f"{failure}; revised plan was invalid: {exc}"
                tracker.fail_task(step.id, error, execution_result)
                recorder.record(
                    ExecutionEventType.REPLANNING_FAILED,
                    "Corrective planning returned an invalid execution plan.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.INVALID_REVISED_PLAN,
                    error=str(exc),
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because the revised plan was invalid.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.INVALID_REVISED_PLAN,
                    error=error,
                )
                self._block_pending(
                    tracker,
                    recorder,
                    "Execution stopped because corrective replanning returned an invalid plan.",
                )
                execution_history.append(current_attempt)
                return (
                    TerminationReason.REPLANNING_FAILED,
                    error,
                    FailureCategory.INVALID_REVISED_PLAN,
                )

            tracker.fail_task(step.id, failure, execution_result)
            try:
                state_manager.apply_revised_plan(revised_plan)
            except StateReconciliationError as exc:
                tracker.record_recovery_error(step.id, str(exc))
                error = f"{failure}; state reconciliation failed: {exc}"
                recorder.record(
                    ExecutionEventType.STATE_RECONCILIATION_FAILED,
                    "The revised plan could not be safely reconciled with task state.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.STATE_RECONCILIATION_FAILURE,
                    error=str(exc),
                )
                recorder.record(
                    ExecutionEventType.TASK_FAILED,
                    "Task failed because revised execution state could not be reconciled.",
                    task_id=step.id,
                    status=TaskStatus.FAILED,
                    failure_category=FailureCategory.STATE_RECONCILIATION_FAILURE,
                    error=error,
                )
                self._block_pending(
                    tracker,
                    recorder,
                    "Execution stopped because task state could not be reconciled.",
                )
                execution_history.append(current_attempt)
                return (
                    TerminationReason.STATE_RECONCILIATION_FAILED,
                    error,
                    FailureCategory.STATE_RECONCILIATION_FAILURE,
                )

            recorder.record(
                ExecutionEventType.PLAN_UPDATED,
                "Corrective plan was validated and reconciled with task state.",
                task_id=step.id,
            )
            execution_history.append(current_attempt)

        if limit_message is not None:
            return (
                TerminationReason.EXECUTION_LIMIT_REACHED,
                limit_message,
                FailureCategory.EXECUTION_LIMIT_EXCEEDED,
            )
        return None, None, None

    def _finish(
        self,
        recorder: ExecutionRecorder,
        objective: str,
        plan: ExecutionPlan,
        tracker: TaskTracker,
        started_at: float,
        termination_reason: TerminationReason | None,
        termination_message: str | None,
        failure_category: FailureCategory | None,
    ) -> ExecutionSummary:
        evaluation: GoalEvaluation | None = None
        outcome = GoalOutcome.FAILURE
        task_states = tracker.states
        if self._duration_expired(started_at):
            self._record_duration_limit(recorder)
            if termination_reason is None:
                termination_reason = TerminationReason.EXECUTION_LIMIT_REACHED
                termination_message = "Execution duration limit reached before final evaluation."
            failure_category = failure_category or FailureCategory.EXECUTION_LIMIT_EXCEEDED
        else:
            try:
                evaluation = self._goal_evaluator.evaluate(
                    objective,
                    plan.success_criteria,
                    plan,
                    task_states,
                    recorder.events,
                )
            except GoalEvaluationError as exc:
                category = self._failure_category(
                    exc, FailureCategory.GOAL_EVALUATION_FAILURE
                )
                recorder.record(
                    ExecutionEventType.GOAL_EVALUATION_FAILED,
                    "Final objective evaluation failed.",
                    failure_category=category,
                    error=str(exc),
                )
                termination_reason = (
                    termination_reason or TerminationReason.GOAL_EVALUATION_FAILED
                )
                termination_message = termination_message or str(exc)
                failure_category = failure_category or category
            except Exception as exc:
                error = self._error_text(exc)
                recorder.record(
                    ExecutionEventType.GOAL_EVALUATION_FAILED,
                    "Final objective evaluation raised an unexpected error.",
                    failure_category=FailureCategory.INTERNAL_APPLICATION_ERROR,
                    error=error,
                )
                termination_reason = (
                    termination_reason or TerminationReason.GOAL_EVALUATION_FAILED
                )
                termination_message = termination_message or error
                failure_category = (
                    failure_category or FailureCategory.INTERNAL_APPLICATION_ERROR
                )
            else:
                outcome = evaluation.outcome
                recorder.record(
                    ExecutionEventType.GOAL_EVALUATED,
                    evaluation.reasoning_summary,
                )
                if termination_reason is None:
                    all_completed = bool(task_states) and all(
                        state.status is TaskStatus.COMPLETED
                        for state in task_states.values()
                    )
                    termination_reason = (
                        TerminationReason.GOAL_EVALUATED
                        if all_completed
                        else TerminationReason.TASKS_FINISHED_WITH_FAILURES
                    )
                    termination_message = (
                        "Final objective evaluation completed."
                        if all_completed
                        else "Execution ended with one or more unresolved tasks."
                    )

        reason = termination_reason or TerminationReason.INTERNAL_ERROR
        message = termination_message or "Execution terminated."
        recorder.record(
            ExecutionEventType.EXECUTION_TERMINATED,
            message,
            failure_category=failure_category,
            error=message if failure_category is not None else None,
        )
        return ExecutionSummary(
            execution_id=recorder.execution_id,
            original_objective=objective,
            goal=plan.goal,
            success_criteria=plan.success_criteria,
            task_states=task_states,
            outcome=outcome,
            goal_evaluation=evaluation,
            termination_reason=reason,
            termination_message=message,
            failure_category=failure_category,
            execution_history=recorder.events,
        )

    def _finish_without_tracker(
        self,
        recorder: ExecutionRecorder,
        objective: str,
        termination_reason: TerminationReason,
        termination_message: str,
        failure_category: FailureCategory,
        *,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionSummary:
        recorder.record(
            ExecutionEventType.EXECUTION_TERMINATED,
            termination_message,
            failure_category=failure_category,
            error=termination_message,
        )
        return ExecutionSummary(
            execution_id=recorder.execution_id,
            original_objective=objective,
            goal=plan.goal if plan is not None else objective,
            success_criteria=plan.success_criteria if plan is not None else [],
            task_states={},
            outcome=GoalOutcome.FAILURE,
            termination_reason=termination_reason,
            termination_message=termination_message,
            failure_category=failure_category,
            execution_history=recorder.events,
        )

    def _record_duration_limit(self, recorder: ExecutionRecorder) -> None:
        recorder.record(
            ExecutionEventType.EXECUTION_LIMIT_REACHED,
            "Maximum execution duration was reached.",
            failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
        )

    @staticmethod
    def _record_cycle_limit(recorder: ExecutionRecorder, message: str) -> None:
        recorder.record(
            ExecutionEventType.EXECUTION_LIMIT_REACHED,
            message,
            failure_category=FailureCategory.EXECUTION_LIMIT_EXCEEDED,
        )

    @staticmethod
    def _block_pending(
        tracker: TaskTracker,
        recorder: ExecutionRecorder,
        reason: str,
    ) -> None:
        before = tracker.states
        tracker.block_pending_tasks(reason)
        after = tracker.states
        PlanExecutor._record_newly_blocked(before, after, recorder)

    @staticmethod
    def _record_newly_blocked(
        before: dict[str, TaskState],
        after: dict[str, TaskState],
        recorder: ExecutionRecorder,
    ) -> None:
        for task_id, state in after.items():
            if (
                state.status is TaskStatus.BLOCKED
                and before[task_id].status is not TaskStatus.BLOCKED
            ):
                recorder.record(
                    ExecutionEventType.TASK_BLOCKED,
                    state.error or "Task was blocked.",
                    task_id=task_id,
                    status=TaskStatus.BLOCKED,
                    error=state.error,
                )

    def _duration_expired(self, started_at: float) -> bool:
        limit = self._limits.max_execution_duration_seconds
        return limit is not None and time.monotonic() - started_at >= limit

    @staticmethod
    def _failure_category(
        error: Exception,
        fallback: FailureCategory,
    ) -> FailureCategory:
        current: BaseException | None = error
        while current is not None:
            category = getattr(current, "failure_category", None)
            if isinstance(category, FailureCategory):
                return category
            if isinstance(category, str):
                try:
                    return FailureCategory(category)
                except ValueError:
                    pass
            current = current.__cause__
        if isinstance(error, (PlanValidationError,)):
            return FailureCategory.PLAN_VALIDATION_FAILURE
        if isinstance(error, (StructuredOutputError,)):
            return FailureCategory.INVALID_STRUCTURED_RESPONSE
        if isinstance(error, PlanningError):
            return fallback
        return fallback

    @staticmethod
    def _error_text(error: Exception) -> str:
        return str(error) or error.__class__.__name__

    @staticmethod
    def _completed_results(tracker: TaskTracker) -> dict[str, str]:
        return {
            task_id: state.result
            for task_id, state in tracker.states.items()
            if state.status is TaskStatus.COMPLETED and state.result is not None
        }

    @staticmethod
    def _format_attempt(
        task_id: str,
        result: str | None,
        error: str | None,
        observation: str,
    ) -> str:
        return (
            f"Task {task_id!r}; result={result!r}; error={error!r}; "
            f"reflection={observation}"
        )

    @staticmethod
    def _build_task_request(
        plan: ExecutionPlan,
        step: PlanStep,
        tracker: TaskTracker,
    ) -> str:
        dependency_results = [
            f"- {dependency}: {tracker.get_state(dependency).result}"
            for dependency in step.dependencies
        ]
        dependencies_context = "\n".join(dependency_results) if dependency_results else "None"
        return (
            f"Overall objective: {plan.goal}\n"
            f"Overall success criteria: {'; '.join(plan.success_criteria)}\n\n"
            f"Task: {step.description}\n"
            f"Expected outcome: {step.expected_outcome}\n"
            f"Completion criteria: {step.completion_criteria}\n"
            f"Completed dependency results:\n{dependencies_context}\n\n"
            "Perform this task and return its result."
        )
