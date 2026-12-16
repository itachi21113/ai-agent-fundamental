"""Evaluate observable task results against task completion criteria."""

from __future__ import annotations

from planning.schemas import PlanStep
from planning.structured_output import (
    GeminiClient,
    StructuredOutputError,
    generate_structured_output,
)

from .schemas import ReflectionResult


class ReflectionError(RuntimeError):
    """Raised when a task outcome cannot be evaluated safely."""


class Reflector:
    """Ask Gemini to evaluate evidence without executing tools or changing state."""

    def __init__(self, client: GeminiClient, model: str) -> None:
        self._client = client
        self._model = model

    def reflect(
        self,
        task: PlanStep,
        *,
        execution_result: str | None = None,
        execution_error: str | None = None,
    ) -> ReflectionResult:
        """Return a structured decision based on a task result or error."""
        if execution_result is None and execution_error is None:
            raise ValueError("An execution result or error is required for reflection.")

        observation = (
            f"Execution result:\n{execution_result}"
            if execution_result is not None
            else "No execution result was returned."
        )
        if execution_error is not None:
            observation += f"\nExecution error:\n{execution_error}"

        prompt = (
            "Evaluate whether the observable execution evidence satisfies the "
            "task's completion criteria. Do not execute tools. Do not provide "
            "private chain-of-thought; return only a concise evidence summary, "
            "any issue, and a recommended action. Use CONTINUE only when the "
            "criteria are clearly satisfied. Use REPLAN when corrective work "
            "could help, or FAIL when it cannot.\n\n"
            f"Task: {task.description}\n"
            f"Expected outcome: {task.expected_outcome}\n"
            f"Completion criteria: {task.completion_criteria}\n\n"
            f"{observation}"
        )
        try:
            return generate_structured_output(
                self._client,
                self._model,
                prompt,
                ReflectionResult,
                "reflection response",
            )
        except StructuredOutputError as exc:
            raise ReflectionError(str(exc)) from exc
