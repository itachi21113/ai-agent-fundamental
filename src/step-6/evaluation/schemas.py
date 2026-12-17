"""Structured outcomes for final objective evaluation."""

from __future__ import annotations

from enum import Enum

from pydantic import field_validator

from planning.schemas import StructuredOutputModel


class GoalOutcome(str, Enum):
    """Overall objective result, distinct from individual task states."""

    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILURE = "FAILURE"


class GoalEvaluation(StructuredOutputModel):
    """Evidence summary against the original objective and success criteria."""

    outcome: GoalOutcome
    reasoning_summary: str
    satisfied_criteria: list[str]
    unsatisfied_criteria: list[str]
    remaining_work: list[str]

    @field_validator("reasoning_summary")
    @classmethod
    def require_reasoning_summary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Evaluation summary must not be empty.")
        return value
