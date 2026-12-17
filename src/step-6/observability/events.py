"""Structured, in-memory lifecycle events for a single execution."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from planning.schemas import TaskStatus

_logger = logging.getLogger(__name__)


class FailureCategory(str, Enum):
    """Failure categories surfaced in events and execution summaries."""

    MODEL_API_FAILURE = "MODEL_API_FAILURE"
    INVALID_STRUCTURED_RESPONSE = "INVALID_STRUCTURED_RESPONSE"
    PLAN_VALIDATION_FAILURE = "PLAN_VALIDATION_FAILURE"
    TASK_EXECUTION_FAILURE = "TASK_EXECUTION_FAILURE"
    INCOMPLETE_TASK_OUTCOME = "INCOMPLETE_TASK_OUTCOME"
    INVALID_REVISED_PLAN = "INVALID_REVISED_PLAN"
    STATE_RECONCILIATION_FAILURE = "STATE_RECONCILIATION_FAILURE"
    EXECUTION_LIMIT_EXCEEDED = "EXECUTION_LIMIT_EXCEEDED"
    GOAL_EVALUATION_FAILURE = "GOAL_EVALUATION_FAILURE"
    INTERNAL_APPLICATION_ERROR = "INTERNAL_APPLICATION_ERROR"
    INVALID_OBJECTIVE = "INVALID_OBJECTIVE"


class TerminationReason(str, Enum):
    """Why a run stopped processing tasks and evaluation."""

    GOAL_EVALUATED = "GOAL_EVALUATED"
    TASKS_FINISHED_WITH_FAILURES = "TASKS_FINISHED_WITH_FAILURES"
    INITIAL_PLANNING_FAILED = "INITIAL_PLANNING_FAILED"
    INITIAL_PLAN_INVALID = "INITIAL_PLAN_INVALID"
    EXECUTION_LIMIT_REACHED = "EXECUTION_LIMIT_REACHED"
    NO_EXECUTABLE_TASKS = "NO_EXECUTABLE_TASKS"
    REPLANNING_FAILED = "REPLANNING_FAILED"
    STATE_RECONCILIATION_FAILED = "STATE_RECONCILIATION_FAILED"
    GOAL_EVALUATION_FAILED = "GOAL_EVALUATION_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    INVALID_OBJECTIVE = "INVALID_OBJECTIVE"


class ExecutionEventType(str, Enum):
    """Lifecycle events emitted by PlanExecutor."""

    EXECUTION_STARTED = "EXECUTION_STARTED"
    PLAN_CREATED = "PLAN_CREATED"
    PLAN_VALIDATED = "PLAN_VALIDATED"
    TASK_STARTED = "TASK_STARTED"
    TASK_EXECUTED = "TASK_EXECUTED"
    TASK_REFLECTED = "TASK_REFLECTED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    TASK_BLOCKED = "TASK_BLOCKED"
    REPLAN_REQUESTED = "REPLAN_REQUESTED"
    PLAN_UPDATED = "PLAN_UPDATED"
    EXECUTION_LIMIT_REACHED = "EXECUTION_LIMIT_REACHED"
    PLANNING_FAILED = "PLANNING_FAILED"
    PLAN_VALIDATION_FAILED = "PLAN_VALIDATION_FAILED"
    REFLECTION_FAILED = "REFLECTION_FAILED"
    REPLANNING_FAILED = "REPLANNING_FAILED"
    STATE_RECONCILIATION_FAILED = "STATE_RECONCILIATION_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    GOAL_EVALUATED = "GOAL_EVALUATED"
    GOAL_EVALUATION_FAILED = "GOAL_EVALUATION_FAILED"
    EXECUTION_TERMINATED = "EXECUTION_TERMINATED"


class ExecutionEvent(BaseModel):
    """One timestamped, inspectable event from an execution run."""

    model_config = ConfigDict(extra="forbid", strict=True)

    event_type: ExecutionEventType
    timestamp: datetime
    execution_id: str
    task_id: str | None = None
    status: TaskStatus | None = None
    failure_category: FailureCategory | None = None
    message: str
    error: str | None = None


class ExecutionRecorder:
    """Collect and log structured events for one in-memory execution."""

    def __init__(self) -> None:
        self._execution_id = str(uuid4())
        self._events: list[ExecutionEvent] = []

    @property
    def execution_id(self) -> str:
        return self._execution_id

    @property
    def events(self) -> list[ExecutionEvent]:
        return [event.model_copy(deep=True) for event in self._events]

    def record(
        self,
        event_type: ExecutionEventType,
        message: str,
        *,
        task_id: str | None = None,
        status: TaskStatus | None = None,
        failure_category: FailureCategory | None = None,
        error: str | None = None,
    ) -> ExecutionEvent:
        event = ExecutionEvent(
            event_type=event_type,
            timestamp=datetime.now(timezone.utc),
            execution_id=self._execution_id,
            task_id=task_id,
            status=status,
            failure_category=failure_category,
            message=message,
            error=error,
        )
        self._events.append(event)
        _logger.info(
            "step6_execution_event",
            extra={"execution_event": event.model_dump(mode="json")},
        )
        return event
