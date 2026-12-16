"""Generate structured execution plans with the configured Gemini client."""

from __future__ import annotations

import logging
import time
from typing import Protocol

from google.genai import errors, types
from pydantic import ValidationError

from .schemas import ExecutionPlan

_SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS = 5
_logger = logging.getLogger(__name__)


class GeminiModels(Protocol):
    """The Gemini content-generation interface used by the planner."""

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse: ...


class GeminiClient(Protocol):
    """The client surface required for plan generation."""

    @property
    def models(self) -> GeminiModels: ...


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
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExecutionPlan,
        )

        try:
            response = self._generate_content(prompt, config)
        except errors.APIError as exc:
            raise PlanningError("Gemini failed to generate an execution plan.") from exc

        response_text = response.text
        if response_text is None or not response_text.strip():
            raise PlanningError("Gemini returned an empty planning response.")

        try:
            return ExecutionPlan.model_validate_json(response_text)
        except ValidationError as exc:
            raise PlanningError(
                "Gemini returned JSON that does not match the ExecutionPlan schema."
            ) from exc

    def _generate_content(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        try:
            return self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )
        except errors.ServerError as exc:
            if exc.code != 503:
                raise
            _logger.warning(
                "Gemini is temporarily unavailable; retrying once in %s seconds.",
                _SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS,
            )
            time.sleep(_SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS)
            return self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )
