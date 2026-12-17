"""In-memory runtime states and dependency readiness for plan tasks."""

from __future__ import annotations

from planning.schemas import ExecutionPlan, PlanStep, TaskState, TaskStatus
from planning.validator import PlanValidator


class InvalidTaskTransitionError(ValueError):
    """Raised when a task state transition is not permitted."""


class TaskReconciliationError(ValueError):
    """Raised when a revised plan conflicts with existing runtime state."""


class TaskTracker:
    """Track task lifecycle independently of the immutable plan definition."""

    def __init__(self, plan: ExecutionPlan) -> None:
        self._steps = {
            step.id: step.model_copy(deep=True) for step in plan.steps
        }
        self._states = {
            step.id: TaskState(task_id=step.id, status=TaskStatus.PENDING)
            for step in plan.steps
        }

    @property
    def states(self) -> dict[str, TaskState]:
        """Return copies of all current states, keyed by task ID."""
        return {
            task_id: state.model_copy(deep=True)
            for task_id, state in self._states.items()
        }

    @property
    def has_pending_tasks(self) -> bool:
        """Whether any task remains eligible for future processing."""
        return any(
            state.status is TaskStatus.PENDING for state in self._states.values()
        )

    def get_state(self, task_id: str) -> TaskState:
        """Return a copy of one task state."""
        try:
            return self._states[task_id].model_copy(deep=True)
        except KeyError as exc:
            raise KeyError(f"Unknown task ID: {task_id!r}.") from exc

    def next_ready_task(self) -> PlanStep | None:
        """Return the first pending task whose dependencies are completed."""
        for task_id, step in self._steps.items():
            state = self._states[task_id]
            if state.status is not TaskStatus.PENDING:
                continue
            if all(
                self._states[dependency].status is TaskStatus.COMPLETED
                for dependency in step.dependencies
            ):
                return step.model_copy(deep=True)
        return None

    def start_task(self, task_id: str) -> None:
        """Transition a ready pending task to RUNNING."""
        state = self._get_internal_state(task_id)
        if state.status is not TaskStatus.PENDING:
            raise InvalidTaskTransitionError(
                f"Task '{task_id}' cannot start from {state.status.value}."
            )
        step = self._steps[task_id]
        if any(
            self._states[dependency].status is not TaskStatus.COMPLETED
            for dependency in step.dependencies
        ):
            raise InvalidTaskTransitionError(
                f"Task '{task_id}' cannot start before its dependencies complete."
            )
        state.result = None
        state.error = None
        state.attempt_count += 1
        state.status = TaskStatus.RUNNING

    def complete_task(self, task_id: str, result: str) -> None:
        """Record the successful controller result and complete a running task."""
        state = self._require_running(task_id)
        state.result = result
        state.error = None
        state.status = TaskStatus.COMPLETED

    def fail_task(
        self,
        task_id: str,
        error: str,
        result: str | None = None,
    ) -> None:
        """Record an unsuccessful execution outcome and fail a running task."""
        state = self._require_running(task_id)
        state.error = error
        if result is not None:
            state.result = result
        state.status = TaskStatus.FAILED

    def block_task(self, task_id: str, reason: str) -> None:
        """Mark a pending task blocked when it can no longer become ready."""
        state = self._get_internal_state(task_id)
        if state.status is not TaskStatus.PENDING:
            raise InvalidTaskTransitionError(
                f"Task '{task_id}' cannot be blocked from {state.status.value}."
            )
        state.error = reason
        state.status = TaskStatus.BLOCKED

    def fail_pending_task(self, task_id: str, error: str) -> None:
        """Fail a task that cannot start because its execution limit was reached."""
        state = self._get_internal_state(task_id)
        if state.status is not TaskStatus.PENDING:
            raise InvalidTaskTransitionError(
                f"Task '{task_id}' cannot fail from {state.status.value}."
            )
        state.error = error
        state.status = TaskStatus.FAILED

    def block_tasks_with_failed_dependencies(self) -> int:
        """Block pending tasks whose prerequisites have failed or been blocked."""
        blocked = 0
        for task_id, step in self._steps.items():
            if self._states[task_id].status is not TaskStatus.PENDING:
                continue
            failed_dependencies = [
                dependency
                for dependency in step.dependencies
                if self._states[dependency].status
                in (TaskStatus.FAILED, TaskStatus.BLOCKED)
            ]
            if failed_dependencies:
                self.block_task(
                    task_id,
                    "Dependencies did not complete: "
                    + ", ".join(failed_dependencies),
                )
                blocked += 1
        return blocked

    def block_pending_tasks(self, reason: str) -> int:
        """Block all pending tasks when the plan cannot make further progress."""
        pending_ids = [
            task_id
            for task_id, state in self._states.items()
            if state.status is TaskStatus.PENDING
        ]
        for task_id in pending_ids:
            self.block_task(task_id, reason)
        return len(pending_ids)

    def record_recovery_error(self, task_id: str, error: str) -> None:
        """Add a recovery failure to an already failed task."""
        state = self._get_internal_state(task_id)
        if state.status is not TaskStatus.FAILED:
            raise InvalidTaskTransitionError(
                f"Task '{task_id}' can only record recovery errors from FAILED."
            )
        state.error = f"{state.error}; Recovery failed: {error}"

    def fail_running_tasks(self, error: str) -> list[str]:
        """Fail any active task after an unrecoverable executor error."""
        running_ids = [
            task_id
            for task_id, state in self._states.items()
            if state.status is TaskStatus.RUNNING
        ]
        for task_id in running_ids:
            self.fail_task(task_id, error)
        return running_ids

    def reconcile_plan(self, revised_plan: ExecutionPlan) -> None:
        """Replace plan steps while preserving all successfully completed state."""
        PlanValidator().validate(revised_plan)
        if any(state.status is TaskStatus.RUNNING for state in self._states.values()):
            raise TaskReconciliationError(
                "Cannot reconcile a plan while a task is RUNNING."
            )

        revised_steps = {
            step.id: step.model_copy(deep=True) for step in revised_plan.steps
        }
        for task_id, state in self._states.items():
            if state.status is not TaskStatus.COMPLETED:
                continue
            revised_step = revised_steps.get(task_id)
            if revised_step is None:
                raise TaskReconciliationError(
                    f"Revised plan removed completed task '{task_id}'."
                )
            if revised_step != self._steps[task_id]:
                raise TaskReconciliationError(
                    f"Revised plan changed completed task '{task_id}'."
                )

        new_states: dict[str, TaskState] = {}
        for step in revised_plan.steps:
            previous = self._states.get(step.id)
            if previous is not None and previous.status is TaskStatus.COMPLETED:
                new_states[step.id] = previous.model_copy(deep=True)
            elif previous is not None:
                new_states[step.id] = TaskState(
                    task_id=step.id,
                    status=TaskStatus.PENDING,
                    attempt_count=previous.attempt_count,
                    result=previous.result,
                    error=previous.error,
                )
            else:
                new_states[step.id] = TaskState(
                    task_id=step.id,
                    status=TaskStatus.PENDING,
                )

        self._steps = revised_steps
        self._states = new_states

    def _require_running(self, task_id: str) -> TaskState:
        state = self._get_internal_state(task_id)
        if state.status is not TaskStatus.RUNNING:
            raise InvalidTaskTransitionError(
                f"Task '{task_id}' can only finish from RUNNING."
            )
        return state

    def _get_internal_state(self, task_id: str) -> TaskState:
        try:
            return self._states[task_id]
        except KeyError as exc:
            raise KeyError(f"Unknown task ID: {task_id!r}.") from exc
