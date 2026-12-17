"""Deterministic validation for execution plans and their dependency graphs."""

from __future__ import annotations

from .schemas import ExecutionPlan


class PlanValidationError(ValueError):
    """Raised when an execution plan is structurally or logically invalid."""


class PlanValidator:
    """Validate plan IDs, references, and acyclic task dependencies."""

    def validate(self, plan: ExecutionPlan) -> None:
        """Raise PlanValidationError when the plan cannot be safely executed."""
        if not plan.goal.strip():
            raise PlanValidationError("Execution plan goal must not be empty.")
        if not plan.success_criteria or any(
            not criterion.strip() for criterion in plan.success_criteria
        ):
            raise PlanValidationError(
                "Execution plan must have non-empty success criteria."
            )
        if len(plan.success_criteria) != len(set(plan.success_criteria)):
            raise PlanValidationError("Success criteria must be unique.")
        if not plan.steps:
            raise PlanValidationError("Execution plan must contain at least one task.")

        step_ids = [step.id for step in plan.steps]
        if any(not task_id.strip() for task_id in step_ids):
            raise PlanValidationError("Task IDs must not be empty.")
        if len(step_ids) != len(set(step_ids)):
            raise PlanValidationError("Task IDs must be unique.")

        known_ids = set(step_ids)
        graph: dict[str, list[str]] = {}
        for step in plan.steps:
            if len(step.dependencies) != len(set(step.dependencies)):
                raise PlanValidationError(
                    f"Task '{step.id}' contains duplicate dependencies."
                )
            for dependency in step.dependencies:
                if dependency not in known_ids:
                    raise PlanValidationError(
                        f"Task '{step.id}' references missing dependency "
                        f"'{dependency}'."
                    )
                if dependency == step.id:
                    raise PlanValidationError(
                        f"Task '{step.id}' cannot depend on itself."
                    )
            graph[step.id] = step.dependencies

        self._validate_acyclic(graph)

    @staticmethod
    def _validate_acyclic(graph: dict[str, list[str]]) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise PlanValidationError(
                    f"Circular dependency detected involving task '{task_id}'."
                )
            if task_id in visited:
                return

            visiting.add(task_id)
            for dependency in graph[task_id]:
                visit(dependency)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in graph:
            visit(task_id)
