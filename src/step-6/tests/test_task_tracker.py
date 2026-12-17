"""Tests for task state transitions and readiness."""

import pytest

from execution.task_tracker import InvalidTaskTransitionError, TaskTracker
from planning.schemas import ExecutionPlan, PlanStep, TaskStatus


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        goal="A goal",
        success_criteria=["Done"],
        steps=[
            PlanStep(
                id="first",
                description="First task",
                expected_outcome="First result",
                completion_criteria="Has a result",
                dependencies=[],
            ),
            PlanStep(
                id="second",
                description="Second task",
                expected_outcome="Second result",
                completion_criteria="Uses first result",
                dependencies=["first"],
            ),
        ],
    )


def test_tracker_initializes_every_task_as_pending() -> None:
    tracker = TaskTracker(_plan())

    assert [state.status for state in tracker.states.values()] == [
        TaskStatus.PENDING,
        TaskStatus.PENDING,
    ]
    assert [state.attempt_count for state in tracker.states.values()] == [0, 0]


def test_readiness_waits_for_dependency_completion() -> None:
    tracker = TaskTracker(_plan())

    ready_task = tracker.next_ready_task()
    assert ready_task is not None
    assert ready_task.id == "first"
    with pytest.raises(InvalidTaskTransitionError, match="before its dependencies"):
        tracker.start_task("second")


def test_completed_dependency_makes_dependent_task_ready() -> None:
    tracker = TaskTracker(_plan())
    tracker.start_task("first")
    tracker.complete_task("first", "First result")

    ready_task = tracker.next_ready_task()
    assert ready_task is not None
    assert ready_task.id == "second"
    assert tracker.get_state("first").result == "First result"


def test_successful_transition_and_result_are_preserved() -> None:
    tracker = TaskTracker(_plan())
    tracker.start_task("first")
    tracker.complete_task("first", "Durable result")

    state = tracker.get_state("first")
    assert state.status is TaskStatus.COMPLETED
    assert state.result == "Durable result"
    assert state.attempt_count == 1


def test_retry_count_and_previous_result_survive_plan_reconciliation() -> None:
    tracker = TaskTracker(_plan())
    tracker.start_task("first")
    tracker.fail_task("first", "Needs more evidence", "Partial result")
    revised = ExecutionPlan(
        goal="A goal",
        success_criteria=["Done"],
        steps=[
            PlanStep(
                id="first",
                description="Retry the first task",
                expected_outcome="A complete result",
                completion_criteria="Has verified evidence",
                dependencies=[],
            ),
            _plan().steps[1],
        ],
    )

    tracker.reconcile_plan(revised)
    state = tracker.get_state("first")
    assert state.status is TaskStatus.PENDING
    assert state.attempt_count == 1
    assert state.result == "Partial result"
    assert state.error == "Needs more evidence"

    tracker.start_task("first")
    assert tracker.get_state("first").attempt_count == 2


def test_tracker_rejects_invalid_transitions() -> None:
    tracker = TaskTracker(_plan())

    with pytest.raises(InvalidTaskTransitionError, match="only finish from RUNNING"):
        tracker.complete_task("first", "No result")

    tracker.start_task("first")
    tracker.complete_task("first", "Done")
    with pytest.raises(InvalidTaskTransitionError, match="cannot start"):
        tracker.start_task("first")


def test_failed_task_can_be_blocked_for_dependents() -> None:
    tracker = TaskTracker(_plan())
    tracker.start_task("first")
    tracker.fail_task("first", "Execution failed")

    assert tracker.get_state("first").status is TaskStatus.FAILED
    assert tracker.block_tasks_with_failed_dependencies() == 1
    assert tracker.get_state("second").status is TaskStatus.BLOCKED
    assert tracker.get_state("second").error == "Dependencies did not complete: first"


def test_pending_task_can_fail_when_its_attempt_limit_is_reached() -> None:
    tracker = TaskTracker(_plan())
    tracker.fail_pending_task("first", "Attempt limit reached")

    state = tracker.get_state("first")
    assert state.status is TaskStatus.FAILED
    assert state.error == "Attempt limit reached"

    with pytest.raises(InvalidTaskTransitionError, match="cannot fail from FAILED"):
        tracker.fail_pending_task("first", "Cannot fail twice")


def test_blocked_task_cannot_be_completed() -> None:
    tracker = TaskTracker(_plan())
    tracker.block_task("first", "Not runnable")

    with pytest.raises(InvalidTaskTransitionError, match="only finish from RUNNING"):
        tracker.complete_task("first", "No result")
