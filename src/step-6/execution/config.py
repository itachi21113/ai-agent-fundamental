"""Centralized limits for one Step 6 execution."""

from pydantic import BaseModel, ConfigDict, Field


class ExecutionLimits(BaseModel):
    """Bounds for task attempts, recovery cycles, and elapsed execution time."""

    model_config = ConfigDict(extra="forbid", strict=True)

    max_task_attempts: int = Field(default=3, ge=1)
    max_replanning_attempts: int = Field(default=3, ge=0)
    max_reflection_cycles: int = Field(default=30, ge=1)
    max_execution_duration_seconds: float | None = Field(default=600.0, gt=0)
