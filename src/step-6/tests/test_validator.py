"""Tests for deterministic execution-plan validation."""

import pytest

from planning.schemas import ExecutionPlan, PlanStep
from planning.validator import PlanValidationError, PlanValidator


def _step(task_id: str, dependencies: list[str] | None = None) -> PlanStep:
    return PlanStep(
        id=task_id,
        description=f"Task {task_id}",
        expected_outcome=f"Outcome {task_id}",
        completion_criteria=f"Criteria {task_id}",
        dependencies=dependencies or [],
    )


def _plan(*steps: PlanStep) -> ExecutionPlan:
    return ExecutionPlan(
        goal="Test goal",
        success_criteria=["Goal achieved"],
        steps=list(steps),
    )


def test_validator_accepts_valid_plan() -> None:
    PlanValidator().validate(_plan(_step("first"), _step("second", ["first"])))


def test_validator_rejects_empty_plan() -> None:
    with pytest.raises(PlanValidationError, match="at least one task"):
        PlanValidator().validate(_plan())


def test_validator_rejects_missing_success_criteria() -> None:
    plan = _plan(_step("task")).model_copy(update={"success_criteria": []})

    with pytest.raises(PlanValidationError, match="non-empty success criteria"):
        PlanValidator().validate(plan)


def test_validator_rejects_duplicate_success_criteria() -> None:
    plan = _plan(_step("task")).model_copy(
        update={"success_criteria": ["same", "same"]}
    )

    with pytest.raises(PlanValidationError, match="criteria must be unique"):
        PlanValidator().validate(plan)


def test_validator_rejects_duplicate_ids() -> None:
    with pytest.raises(PlanValidationError, match="unique"):
        PlanValidator().validate(_plan(_step("same"), _step("same")))


@pytest.mark.parametrize("task_id", ["", "  "])
def test_validator_rejects_empty_ids(task_id: str) -> None:
    with pytest.raises(PlanValidationError, match="must not be empty"):
        PlanValidator().validate(_plan(_step(task_id)))


def test_validator_rejects_missing_dependency() -> None:
    with pytest.raises(PlanValidationError, match="missing dependency"):
        PlanValidator().validate(_plan(_step("task", ["unknown"])))


def test_validator_rejects_self_dependency() -> None:
    with pytest.raises(PlanValidationError, match="cannot depend on itself"):
        PlanValidator().validate(_plan(_step("task", ["task"])))


def test_validator_rejects_circular_dependency() -> None:
    with pytest.raises(PlanValidationError, match="Circular dependency"):
        PlanValidator().validate(
            _plan(_step("first", ["second"]), _step("second", ["first"]))
        )


def test_validator_rejects_duplicate_dependencies() -> None:
    with pytest.raises(PlanValidationError, match="duplicate dependencies"):
        PlanValidator().validate(_plan(_step("task", ["prerequisite", "prerequisite"]),
                                      _step("prerequisite")))
