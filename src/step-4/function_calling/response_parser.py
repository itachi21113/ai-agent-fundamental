"""Parse Gemini responses without executing any requested functions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from google.genai import types


class GeminiResponseError(ValueError):
    """Raised when a Gemini response cannot be parsed for manual handling."""


class UnsupportedFunctionCallError(GeminiResponseError):
    """Raised when a response contains unsupported function-call behavior."""


@dataclass(frozen=True)
class ParsedFunctionCall:
    """The function name and arguments requested by Gemini."""

    name: str
    arguments: Mapping[str, Any]
    call_id: str | None


@dataclass(frozen=True)
class ParsedGeminiResponse:
    """Parsed response data and the unmodified model content, when present."""

    text: str | None
    function_call: ParsedFunctionCall | None
    original_content: types.Content


class GeminiResponseParser:
    """Distinguish text from a single function call in Gemini's first candidate."""

    def parse(
        self,
        response: types.GenerateContentResponse,
    ) -> ParsedGeminiResponse:
        candidates = response.candidates
        if not candidates or candidates[0].content is None:
            raise GeminiResponseError("Gemini returned no candidate content.")

        original_content = candidates[0].content
        calls = [
            part.function_call
            for part in original_content.parts or []
            if part.function_call is not None
        ]
        if len(calls) > 1:
            raise UnsupportedFunctionCallError(
                "Gemini returned multiple function calls; only one is supported."
            )
        if calls:
            call = calls[0]
            if not call.name:
                raise GeminiResponseError(
                    "Gemini returned a function call without a name."
                )
            arguments = call.args or {}
            if not isinstance(arguments, Mapping):
                raise GeminiResponseError(
                    "Gemini returned function arguments that are not an object."
                )
            return ParsedGeminiResponse(
                text=None,
                function_call=ParsedFunctionCall(
                    name=call.name,
                    arguments=dict(arguments),
                    call_id=call.id,
                ),
                original_content=original_content,
            )

        text = response.text
        if text is None:
            raise GeminiResponseError("Gemini returned neither text nor a function call.")
        return ParsedGeminiResponse(
            text=text,
            function_call=None,
            original_content=original_content,
        )
