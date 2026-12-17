"""Shared Gemini JSON generation and local Pydantic validation."""

from __future__ import annotations

import logging
import time
from typing import Protocol, TypeVar

from google.genai import errors, types
from pydantic import BaseModel, ValidationError


_SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS = 5
_logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


class GeminiModels(Protocol):
    """The Gemini content-generation interface used by Step 6."""

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse: ...


class GeminiClient(Protocol):
    """The client surface required for structured output generation."""

    @property
    def models(self) -> GeminiModels: ...


class StructuredOutputError(RuntimeError):
    """Raised when Gemini cannot return locally valid structured JSON."""

    def __init__(self, message: str, *, failure_category: str) -> None:
        self.failure_category = failure_category
        super().__init__(message)


def generate_structured_output(
    client: GeminiClient,
    model: str,
    prompt: str,
    response_model: type[ModelT],
    response_label: str,
) -> ModelT:
    """Request schema-constrained JSON and validate it with Pydantic."""
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=response_model,
    )
    try:
        response = _generate_content(client, model, prompt, config)
    except errors.APIError as exc:
        raise StructuredOutputError(
            f"Gemini failed to generate {response_label}.",
            failure_category="MODEL_API_FAILURE",
        ) from exc

    response_text = response.text
    if response_text is None or not response_text.strip():
        raise StructuredOutputError(
            f"Gemini returned an empty {response_label}.",
            failure_category="INVALID_STRUCTURED_RESPONSE",
        )

    try:
        return response_model.model_validate_json(response_text)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"Gemini returned JSON that does not match the "
            f"{response_label} schema.",
            failure_category="INVALID_STRUCTURED_RESPONSE",
        ) from exc


def _generate_content(
    client: GeminiClient,
    model: str,
    prompt: str,
    config: types.GenerateContentConfig,
) -> types.GenerateContentResponse:
    try:
        return client.models.generate_content(
            model=model,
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
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
