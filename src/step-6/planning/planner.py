"""Generate structured execution plans with the configured Gemini client."""

from __future__ import annotations

from .schemas import ExecutionPlan
from .structured_output import (
    GeminiClient,
    StructuredOutputError,
    generate_structured_output,
)


class PlanningError(RuntimeError):
    """Raised when Gemini cannot produce a valid structured plan."""


class Planner:
    """Ask Gemini for a plan without executing tools or managing task state."""

    def __init__(self, client: GeminiClient, model: str) -> None:
        self._client = client
        self._model = model

    def create_plan(self, objective: str) -> ExecutionPlan:
        """Generate and locally validate an execution plan for an objective."""
        if not objective.strip():
            raise ValueError("Objective must not be empty.")

        prompt = (
            "Create a finite, dependency-aware execution plan for this objective:\n"
            f"{objective}\n\n"
            "Return only an ExecutionPlan JSON object with goal, "
            "success_criteria, and steps. Each step must have id, description, "
            "expected_outcome, completion_criteria, and dependencies. "
            "Do not include runtime task statuses. Use dependencies as IDs of "
            "prerequisite steps, and ensure the plan is executable."
        )
        try:
            return generate_structured_output(
                self._client,
                self._model,
                prompt,
                ExecutionPlan,
                "planning response",
            )
        except StructuredOutputError as exc:
            raise PlanningError(str(exc)) from exc
