"""Final execution summaries containing task and goal-level outcomes."""

from pydantic import BaseModel, ConfigDict, Field

from evaluation.schemas import GoalEvaluation, GoalOutcome
from observability.events import (
    ExecutionEvent,
    FailureCategory,
    TerminationReason,
)
from planning.schemas import TaskState, TaskStatus


class ExecutionSummary(BaseModel):
    """Observable result of one objective execution."""

    model_config = ConfigDict(extra="forbid", strict=True)

    execution_id: str
    original_objective: str
    goal: str
    success_criteria: list[str]
    task_states: dict[str, TaskState]
    outcome: GoalOutcome
    goal_evaluation: GoalEvaluation | None = None
    termination_reason: TerminationReason
    termination_message: str
    failure_category: FailureCategory | None = None
    execution_history: list[ExecutionEvent] = Field(default_factory=list)

    @property
    def all_tasks_completed(self) -> bool:
        """Whether every task in the final plan passed reflection."""
        return bool(self.task_states) and all(
            state.status is TaskStatus.COMPLETED
            for state in self.task_states.values()
        )
