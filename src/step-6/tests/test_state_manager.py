"""Tests for safe plan reconciliation through the TaskTracker."""

import pytest

from execution.state_manager import (
    ExecutionStateManager,
    StateReconciliationError,
)
from execution.task_tracker import TaskReconciliationError, TaskTracker
from planning.schemas import ExecutionPlan, PlanStep, TaskStatus
from planning.validator import PlanValidationError


def _step(
    task_id: str,
    dependencies: list[str] | None = None,
    *,
    description: str | None = None,
) -> PlanStep:
    return PlanStep(
        id=task_id,
        description=description or f"Do {task_id}.",
        expected_outcome=f"Result for {task_id}.",
        completion_criteria=f"Verify {task_id}.",
        dependencies=dependencies or [],
    )


def _plan(*steps: PlanStep) -> ExecutionPlan:
    return ExecutionPlan(
        goal="Original objective",
        success_criteria=["Objective met"],
        steps=list(steps),
    )


def test_reconciliation_preserves_completed_state_and_result() -> None:
    completed = _step("completed")
    manager = ExecutionStateManager(_plan(completed, _step("unfinished")))
    tracker = manager.task_tracker
    tracker.start_task("completed")
    tracker.complete_task("completed", "Trusted result")
    revised = _plan(completed, _step("corrective"))

    manager.apply_revised_plan(revised)

    state = tracker.get_state("completed")
    assert state.status is TaskStatus.COMPLETED
    assert state.result == "Trusted result"
    assert [step.id for step in manager.active_plan.steps] == [
        "completed",
        "corrective",
    ]


def test_new_tasks_start_pending_and_retained_incomplete_tasks_reset() -> None:
    completed = _step("completed")
    unfinished = _step("unfinished")
    manager = ExecutionStateManager(_plan(completed, unfinished, _step("obsolete")))
    tracker = manager.task_tracker
    tracker.start_task("completed")
    tracker.complete_task("completed", "Keep this result")
    tracker.start_task("unfinished")
    tracker.fail_task("unfinished", "Previous attempt failed", "Partial result")

    revised_unfinished = _step(
        "unfinished",
        ["completed"],
        description="Retry with better evidence.",
    )
    manager.apply_revised_plan(
        _plan(completed, revised_unfinished, _step("new", ["unfinished"]))
    )

    assert tracker.get_state("unfinished").status is TaskStatus.PENDING
    assert tracker.get_state("unfinished").result == "Partial result"
    assert tracker.get_state("unfinished").error == "Previous attempt failed"
    assert tracker.get_state("new").status is TaskStatus.PENDING
    assert tracker.get_state("completed").result == "Keep this result"
    tracker.start_task("unfinished")
    assert tracker.get_state("unfinished").result is None
    assert tracker.get_state("unfinished").error is None
    with pytest.raises(KeyError, match="Unknown task ID"):
        tracker.get_state("obsolete")


@pytest.mark.parametrize("change_kind", ["modified", "removed"])
def test_completed_task_cannot_be_modified_or_removed(
    change_kind: str,
) -> None:
    completed = _step("completed")
    manager = ExecutionStateManager(_plan(completed, _step("failed")))
    tracker = manager.task_tracker
    tracker.start_task("completed")
    tracker.complete_task("completed", "Durable result")
    before = manager.active_plan
    if change_kind == "modified":
        replacement = _step("completed", description="Changed task.")
        revised = _plan(replacement, _step("failed"))
    else:
        revised = _plan(_step("failed"))

    with pytest.raises(StateReconciliationError, match="completed task"):
        manager.apply_revised_plan(revised)

    assert manager.active_plan == before
    assert tracker.get_state("completed").status is TaskStatus.COMPLETED
    assert tracker.get_state("completed").result == "Durable result"


def test_invalid_revised_plan_is_rejected_without_state_changes() -> None:
    manager = ExecutionStateManager(_plan(_step("first")))
    invalid = _plan(_step("first", ["missing"]))

    with pytest.raises(PlanValidationError, match="missing dependency"):
        manager.apply_revised_plan(invalid)

    assert manager.active_plan.steps == [_step("first")]
    assert manager.task_tracker.get_state("first").status is TaskStatus.PENDING


def test_revised_plan_cannot_change_original_goal_or_criteria() -> None:
    manager = ExecutionStateManager(_plan(_step("task")))
    changed = ExecutionPlan(
        goal="Changed objective",
        success_criteria=["Different criterion"],
        steps=[_step("task")],
    )

    with pytest.raises(StateReconciliationError, match="original goal"):
        manager.apply_revised_plan(changed)

    assert manager.active_plan.goal == "Original objective"
    assert manager.task_tracker.get_state("task").status is TaskStatus.PENDING


def test_tracker_dependencies_are_updated_after_reconciliation() -> None:
    completed = _step("completed")
    manager = ExecutionStateManager(_plan(completed, _step("old", ["completed"])))
    tracker = manager.task_tracker
    tracker.start_task("completed")
    tracker.complete_task("completed", "Verified")
    manager.apply_revised_plan(
        _plan(completed, _step("new", ["completed"]), _step("later", ["new"]))
    )

    next_task = tracker.next_ready_task()
    assert next_task is not None
    assert next_task.id == "new"
    tracker.start_task("new")
    tracker.complete_task("new", "New result")
    next_task = tracker.next_ready_task()
    assert next_task is not None
    assert next_task.id == "later"


def test_task_tracker_remains_the_only_owner_of_runtime_state() -> None:
    manager = ExecutionStateManager(_plan(_step("task")))
    tracker = manager.task_tracker
    exposed_states = tracker.states
    exposed_states["task"].status = TaskStatus.COMPLETED
    exposed_plan = manager.active_plan
    exposed_plan.steps[0].description = "Mutated copy."
    ready_task = tracker.next_ready_task()
    assert ready_task is not None
    ready_task.description = "Another mutated copy."

    assert manager.task_tracker is tracker
    assert tracker.get_state("task").status is TaskStatus.PENDING
    assert not hasattr(manager, "states")
    assert manager.active_plan.steps[0].description == "Do task."
    current_ready_task = tracker.next_ready_task()
    assert current_ready_task is not None
    assert current_ready_task.description == "Do task."


def test_tracker_rejects_reconciliation_while_a_task_is_running() -> None:
    plan = _plan(_step("task"))
    tracker = TaskTracker(plan)
    tracker.start_task("task")

    with pytest.raises(TaskReconciliationError, match="RUNNING"):
        tracker.reconcile_plan(plan)
