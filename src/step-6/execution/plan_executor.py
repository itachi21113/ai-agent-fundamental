"""Execute, reflect on, and safely replan task outcomes through Step 5."""

from __future__ import annotations

from typing import Protocol

from planning.replanner import ReplanningError
from planning.schemas import ExecutionPlan, ExecutionSummary, PlanStep, TaskStatus
from planning.validator import PlanValidationError, PlanValidator
from reflection.reflector import ReflectionError
from reflection.schemas import RecommendedAction, ReflectionResult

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


class PlanExecutor:
    """Coordinate validated planning, reflection, state reconciliation, and Step 5."""

    def __init__(
        self,
        agent_controller: AgentRunner,
        reflector: OutcomeReflector,
        replanner: PlanReplanner,
        *,
        max_replanning_attempts: int = 3,
    ) -> None:
        if (
            isinstance(max_replanning_attempts, bool)
            or not isinstance(max_replanning_attempts, int)
            or max_replanning_attempts < 0
        ):
            raise ValueError("max_replanning_attempts must be a non-negative integer.")

        self._agent_controller = agent_controller
        self._reflector = reflector
        self._replanner = replanner
        self._max_replanning_attempts = max_replanning_attempts

    def execute(self, plan: ExecutionPlan) -> ExecutionSummary:
        """Run tasks until complete, blocked, or an unrecoverable error occurs."""
        state_manager = ExecutionStateManager(plan)
        tracker = state_manager.task_tracker
        execution_history: list[str] = []
        replanning_attempts = 0

        while tracker.has_pending_tasks:
            step = tracker.next_ready_task()
            if step is None:
                while tracker.has_pending_tasks:
                    if tracker.block_tasks_with_failed_dependencies() == 0:
                        break
                if tracker.has_pending_tasks:
                    tracker.block_pending_tasks(
                        "No executable task remains; dependencies cannot be satisfied."
                    )
                break

            active_plan = state_manager.active_plan
            tracker.start_task(step.id)
            request = self._build_task_request(active_plan, step, tracker)
            execution_result: str | None = None
            execution_error: str | None = None
            try:
                execution_result = self._agent_controller.run(request)
            except Exception as exc:
                execution_error = str(exc) or exc.__class__.__name__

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
                execution_history.append(
                    self._format_attempt(step.id, execution_result, execution_error, failure)
                )
                continue

            if reflection.success and execution_error is None:
                tracker.complete_task(
                    step.id,
                    execution_result if execution_result is not None else "",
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
                execution_history.append(
                    self._format_attempt(
                        step.id, execution_result, execution_error, failure
                    )
                )
                continue

            if replanning_attempts >= self._max_replanning_attempts:
                tracker.fail_task(
                    step.id,
                    f"{failure}; maximum replanning attempts "
                    f"({self._max_replanning_attempts}) reached.",
                    execution_result,
                )
                execution_history.append(
                    self._format_attempt(
                        step.id, execution_result, execution_error, failure
                    )
                )
                continue

            current_attempt = self._format_attempt(
                step.id,
                execution_result,
                execution_error,
                reflection.observation_summary,
            )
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
                PlanValidator().validate(revised_plan)
                tracker.fail_task(step.id, failure, execution_result)
                state_manager.apply_revised_plan(revised_plan)
            except (ReplanningError, PlanValidationError, StateReconciliationError) as exc:
                state = tracker.get_state(step.id)
                if state.status is TaskStatus.RUNNING:
                    tracker.fail_task(
                        step.id,
                        f"{failure}; recovery failed: {exc}",
                        execution_result,
                    )
                elif state.status is TaskStatus.FAILED:
                    tracker.record_recovery_error(step.id, str(exc))
                execution_history.append(
                    self._format_attempt(
                        step.id,
                        execution_result,
                        execution_error,
                        f"{failure}; recovery failed: {exc}",
                    )
                )
                tracker.block_pending_tasks(
                    "Execution stopped because corrective replanning failed."
                )
                break

            replanning_attempts += 1
            execution_history.append(current_attempt)

        return ExecutionSummary(
            goal=state_manager.active_plan.goal,
            success_criteria=state_manager.active_plan.success_criteria,
            task_states=tracker.states,
        )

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
        dependencies_context = (
            "\n".join(dependency_results)
            if dependency_results
            else "None"
        )
        return (
            f"Overall objective: {plan.goal}\n"
            f"Overall success criteria: {'; '.join(plan.success_criteria)}\n\n"
            f"Task: {step.description}\n"
            f"Expected outcome: {step.expected_outcome}\n"
            f"Completion criteria: {step.completion_criteria}\n"
            f"Completed dependency results:\n{dependencies_context}\n\n"
            "Perform this task and return its result."
        )
