"""Run one manual Gemini function-calling interaction."""

from __future__ import annotations

import logging
import time
from typing import Protocol

from google.genai import errors, types

from tool_adapter import GeminiToolAdapter

from .function_dispatcher import FunctionDispatcher
from .function_response_formatter import FunctionResponseFormatter
from .response_parser import (
    GeminiResponseParser,
    UnsupportedFunctionCallError,
)

_SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS = 5
_logger = logging.getLogger(__name__)


class GeminiModels(Protocol):
    """Narrow client interface used by the orchestrator and its tests."""

    def generate_content(
        self,
        *,
        model: str,
        contents: types.Content | list[types.Content],
        config: types.GenerateContentConfig | None = None,
    ) -> types.GenerateContentResponse: ...


class GeminiClient(Protocol):
    """The portion of the Gemini client required for content generation."""

    @property
    def models(self) -> GeminiModels: ...


class ManualFunctionCallingOrchestrator:
    """Perform at most one tool call, with all execution remaining local."""

    def __init__(
        self,
        client: GeminiClient,
        model: str,
        tool_adapter: GeminiToolAdapter,
        dispatcher: FunctionDispatcher,
        parser: GeminiResponseParser | None = None,
        formatter: FunctionResponseFormatter | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._tool_adapter = tool_adapter
        self._dispatcher = dispatcher
        self._parser = parser if parser is not None else GeminiResponseParser()
        self._formatter = (
            formatter if formatter is not None else FunctionResponseFormatter()
        )

    def _generate_content(
        self,
        contents: types.Content | list[types.Content],
        config: types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        try:
            return self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except errors.ServerError as error:
            if error.code != 503:
                raise
            _logger.warning(
                "Gemini is temporarily unavailable; retrying once in %s seconds.",
                _SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS,
            )
            time.sleep(_SERVICE_UNAVAILABLE_RETRY_DELAY_SECONDS)
            return self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )

    def run(self, user_request: str) -> str:
        """Return a text answer after zero or one manually dispatched tool call."""
        if not user_request.strip():
            raise ValueError("User request must not be empty.")

        user_content = types.Content(
            role="user",
            parts=[types.Part(text=user_request)],
        )
        config = types.GenerateContentConfig(
            tools=[self._tool_adapter.to_gemini_tool()],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )
        response = self._generate_content(user_content, config)
        parsed = self._parser.parse(response)
        if parsed.function_call is None:
            if parsed.text is None:
                raise RuntimeError("Parsed Gemini text response had no text.")
            return parsed.text

        function_call = parsed.function_call
        result = self._dispatcher.dispatch(
            function_call.name,
            function_call.arguments,
        )
        function_response = self._formatter.format(
            function_call.name,
            result,
            function_call.call_id,
        )
        function_response_content = types.Content(
            role="user",
            parts=[function_response],
        )
        final_response = self._generate_content(
            [
                user_content,
                parsed.original_content,
                function_response_content,
            ],
            config,
        )
        final_parsed = self._parser.parse(final_response)
        if final_parsed.function_call is not None:
            raise UnsupportedFunctionCallError(
                "Gemini requested another function call; repeated calls are unsupported."
            )
        if final_parsed.text is None:
            raise RuntimeError("Parsed final Gemini response had no text.")
        return final_parsed.text
