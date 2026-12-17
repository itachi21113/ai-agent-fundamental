"""Pydantic models for plan definitions and runtime task state."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StructuredOutputModel(BaseModel):
    """Keep local validation strict without unsupported Gemini schema extras."""

    model_config = ConfigDict(extra="ignore", strict=True)

    @model_validator(mode="before")
    @classmethod
    def reject_unknown_fields(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            unknown_fields = set(value).difference(cls.model_fields)
            if unknown_fields:
                fields = ", ".join(sorted(unknown_fields))
                raise ValueError(f"Unexpected fields: {fields}.")
        return value


class PlanStep(StructuredOutputModel):
    """A single unit of work in an execution plan."""

    id: str
    description: str
    expected_outcome: str
    completion_criteria: str
    dependencies: list[str]


class ExecutionPlan(StructuredOutputModel):
    """An objective and its proposed, dependency-linked tasks."""

    goal: str
    success_criteria: list[str]
    steps: list[PlanStep]


class TaskStatus(str, Enum):
    """Runtime status; task statuses are never part of generated plans."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


class TaskState(BaseModel):
    """Mutable execution state maintained separately from a plan step."""

    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: str
    status: TaskStatus
    attempt_count: int = Field(default=0, ge=0)
    result: str | None = None
    error: str | None = None
