"""Reconcile revised plans through the authoritative TaskTracker."""

from __future__ import annotations

from planning.schemas import ExecutionPlan
from planning.validator import PlanValidator

from .task_tracker import TaskTracker, TaskReconciliationError


class StateReconciliationError(RuntimeError):
    """Raised when a revised plan cannot be applied to execution state."""


class ExecutionStateManager:
    """Coordinate plan changes without storing task statuses itself."""

    def __init__(self, initial_plan: ExecutionPlan) -> None:
        PlanValidator().validate(initial_plan)
        self._active_plan = initial_plan.model_copy(deep=True)
        self._task_tracker = TaskTracker(self._active_plan)

    @property
    def active_plan(self) -> ExecutionPlan:
        """Return a copy of the active plan."""
        return self._active_plan.model_copy(deep=True)

    @property
    def task_tracker(self) -> TaskTracker:
        """Return the sole owner of task execution state."""
        return self._task_tracker

    def apply_revised_plan(self, revised_plan: ExecutionPlan) -> None:
        """Validate and reconcile a replacement plan atomically."""
        PlanValidator().validate(revised_plan)
        if revised_plan.goal != self._active_plan.goal:
            raise StateReconciliationError(
                "A revised plan must preserve the original goal."
            )
        if revised_plan.success_criteria != self._active_plan.success_criteria:
            raise StateReconciliationError(
                "A revised plan must preserve the original success criteria."
            )
        try:
            self._task_tracker.reconcile_plan(revised_plan)
        except TaskReconciliationError as exc:
            raise StateReconciliationError(str(exc)) from exc
        self._active_plan = revised_plan.model_copy(deep=True)
