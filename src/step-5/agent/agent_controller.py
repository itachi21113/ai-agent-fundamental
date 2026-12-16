"""Iteratively handle sequential Gemini function calls."""

from __future__ import annotations

from google.genai import types

from function_calling import (
    FunctionDispatcher,
    FunctionResponseFormatter,
    GeminiResponseParser,
)
from function_calling.orchestrator import GeminiClient
from tool_adapter import GeminiToolAdapter


class ToolCallLimitExceededError(RuntimeError):
    """Raised when Gemini requests more tool calls than the configured limit."""

    def __init__(self, max_tool_calls: int) -> None:
        self.max_tool_calls = max_tool_calls
        super().__init__(
            f"Maximum tool-call limit ({max_tool_calls}) reached."
        )


class AgentController:
    """Run a user request through sequential model and tool interactions."""

    def __init__(
        self,
        client: GeminiClient,
        model: str,
        tool_adapter: GeminiToolAdapter,
        parser: GeminiResponseParser,
        dispatcher: FunctionDispatcher,
        formatter: FunctionResponseFormatter,
        max_tool_calls: int,
    ) -> None:
        if (
            isinstance(max_tool_calls, bool)
            or not isinstance(max_tool_calls, int)
            or max_tool_calls < 0
        ):
            raise ValueError("max_tool_calls must be a non-negative integer.")

        self._client = client
        self._model = model
        self._tool_adapter = tool_adapter
        self._parser = parser
        self._dispatcher = dispatcher
        self._formatter = formatter
        self._max_tool_calls = max_tool_calls

    def run(self, user_request: str) -> str:
        """Return Gemini's final text after zero or more tool executions."""
        if not user_request.strip():
            raise ValueError("User request must not be empty.")

        history = [
            types.Content(
                role="user",
                parts=[types.Part(text=user_request)],
            )
        ]
        config = types.GenerateContentConfig(
            tools=[self._tool_adapter.to_gemini_tool()],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )
        tool_call_count = 0

        print("========== HISTORY ==========")
        print("parts of history", history)
        print("=============================")
        print("========== CONFIG ==========")
        print("config", config)
        print("=============================")

        while True:
            response = self._client.models.generate_content(
                model=self._model,
                contents=list(history),
                config=config,
            )
            # DEBUG: Inspect Gemini's raw response
            print("\n========== RAW GEMINI RESPONSE ==========")
            print(response)
            print("=========================================\n")

            parsed = self._parser.parse(response)
            function_calls = parsed.function_calls

            print("========== FUNCTION CALLS ==========")
            print("function_calls", function_calls)
            print("==========================================\n")
            if not function_calls:
                if parsed.text is None:
                    raise RuntimeError("Parsed Gemini text response had no text.")
                history.append(parsed.original_content)
                return parsed.text

            if len(function_calls) > self._max_tool_calls - tool_call_count:
                raise ToolCallLimitExceededError(self._max_tool_calls)

            history.append(parsed.original_content)
            function_responses = []
            for function_call in function_calls:
                result = self._dispatcher.dispatch(
                    function_call.name,
                    function_call.arguments,
                )
                function_responses.append(
                    self._formatter.format(
                        function_call.name,
                        result,
                        function_call.call_id,
                    )
                )
            tool_call_count += len(function_calls)
            history.append(
                types.Content(
                    role="user",
                    parts=function_responses,
                )
            )
