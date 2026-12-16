"""Structured reflection decisions for task execution outcomes."""

from __future__ import annotations

from enum import Enum

from pydantic import field_validator, model_validator

from planning.schemas import StructuredOutputModel


class RecommendedAction(str, Enum):
    """Python-controlled next step after evaluating a task outcome."""

    CONTINUE = "CONTINUE"
    REPLAN = "REPLAN"
    FAIL = "FAIL"


class ReflectionResult(StructuredOutputModel):
    """A concise evaluation of observable task evidence."""

    success: bool
    observation_summary: str
    issue: str | None = None
    recommended_action: RecommendedAction

    @field_validator("observation_summary")
    @classmethod
    def require_observation_summary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Observation summary must not be empty.")
        return value

    @model_validator(mode="after")
    def validate_recommended_action(self) -> ReflectionResult:
        if self.success and self.recommended_action is not RecommendedAction.CONTINUE:
            raise ValueError("A successful reflection must recommend CONTINUE.")
        if (
            not self.success
            and self.recommended_action is RecommendedAction.CONTINUE
        ):
            raise ValueError("An unsuccessful reflection cannot recommend CONTINUE.")
        return self
