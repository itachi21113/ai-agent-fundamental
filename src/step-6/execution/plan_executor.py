"""Execute validated plan tasks sequentially through Step 5."""

from __future__ import annotations

from typing import Protocol

from planning.schemas import ExecutionPlan, ExecutionSummary, PlanStep
from planning.validator import PlanValidator

from .task_tracker import TaskTracker


class AgentRunner(Protocol):
    """The public Step 5 interface required for one delegated task."""

    def run(self, user_request: str) -> str: ...


class PlanExecutor:
    """Coordinate plan readiness and delegate each task to AgentController."""

    def __init__(self, agent_controller: AgentRunner) -> None:
        self._agent_controller = agent_controller

    def execute(self, plan: ExecutionPlan) -> ExecutionSummary:
        """Execute all runnable tasks and return their final states and results."""
        PlanValidator().validate(plan)
        tracker = TaskTracker(plan)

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

            tracker.start_task(step.id)
            request = self._build_task_request(plan, step, tracker)
            try:
                result = self._agent_controller.run(request)
            except Exception as exc:
                tracker.fail_task(step.id, str(exc) or exc.__class__.__name__)
            else:
                tracker.complete_task(step.id, result)

        return ExecutionSummary(
            goal=plan.goal,
            success_criteria=plan.success_criteria,
            task_states=tracker.states,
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
