"""Evaluate the original objective against final execution evidence."""

from __future__ import annotations

import json

from planning.schemas import ExecutionPlan, TaskState, TaskStatus
from planning.structured_output import (
    GeminiClient,
    StructuredOutputError,
    generate_structured_output,
)

from observability.events import ExecutionEvent

from .schemas import GoalEvaluation, GoalOutcome


class GoalEvaluationError(RuntimeError):
    """Raised when the final objective cannot be evaluated reliably."""


class GoalEvaluator:
    """Return a structured goal-level result separate from task reflection."""

    def __init__(self, client: GeminiClient, model: str) -> None:
        self._client = client
        self._model = model

    def evaluate(
        self,
        objective: str,
        success_criteria: list[str],
        final_plan: ExecutionPlan,
        task_states: dict[str, TaskState],
        execution_history: list[ExecutionEvent],
    ) -> GoalEvaluation:
        """Evaluate goal criteria using all final task and event evidence."""
        completed_results = {
            task_id: state.result
            for task_id, state in task_states.items()
            if state.status is TaskStatus.COMPLETED and state.result is not None
        }
        unresolved_tasks = {
            task_id: {
                "status": state.status.value,
                "error": state.error,
                "result": state.result,
            }
            for task_id, state in task_states.items()
            if state.status is not TaskStatus.COMPLETED
        }
        prompt = (
            "Evaluate whether the original objective and each original success "
            "criterion are supported by the execution evidence. Do not execute "
            "tools. Do not provide private chain-of-thought; return a concise "
            "evidence summary. Copy each criterion exactly into either "
            "satisfied_criteria or unsatisfied_criteria. Do not claim SUCCESS "
            "if criteria are unsatisfied, work remains, or any task is not "
            "COMPLETED. All tasks completed alone does not prove objective "
            "success. Return only a GoalEvaluation JSON object.\n\n"
            f"Original objective: {objective}\n"
            f"Original success criteria: "
            f"{json.dumps(success_criteria, ensure_ascii=False)}\n"
            f"Final plan: {final_plan.model_dump_json()}\n"
            f"Completed task results: "
            f"{json.dumps(completed_results, ensure_ascii=False)}\n"
            f"Unresolved task information: "
            f"{json.dumps(unresolved_tasks, ensure_ascii=False)}\n"
            f"Execution history: "
            f"{json.dumps([event.model_dump(mode='json') for event in execution_history], ensure_ascii=False)}"
        )
        try:
            evaluation = generate_structured_output(
                self._client,
                self._model,
                prompt,
                GoalEvaluation,
                "goal evaluation response",
            )
        except StructuredOutputError as exc:
            raise GoalEvaluationError(str(exc)) from exc

        self._validate_evaluation(evaluation, success_criteria, task_states)
        return evaluation

    @staticmethod
    def _validate_evaluation(
        evaluation: GoalEvaluation,
        success_criteria: list[str],
        task_states: dict[str, TaskState],
    ) -> None:
        categorized_criteria = (
            evaluation.satisfied_criteria + evaluation.unsatisfied_criteria
        )
        if (
            len(categorized_criteria) != len(set(categorized_criteria))
            or set(categorized_criteria) != set(success_criteria)
        ):
            raise GoalEvaluationError(
                "Evaluation must classify every original success criterion exactly once."
            )
        if evaluation.outcome is GoalOutcome.SUCCESS:
            if evaluation.unsatisfied_criteria or evaluation.remaining_work:
                raise GoalEvaluationError(
                    "Evaluation cannot report SUCCESS with unsatisfied criteria "
                    "or remaining work."
                )
            if not task_states or any(
                state.status is not TaskStatus.COMPLETED
                for state in task_states.values()
            ):
                raise GoalEvaluationError(
                    "Evaluation cannot report SUCCESS while tasks remain unresolved."
                )
