"""Parse Gemini responses without executing any requested functions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from google.genai import types


_BLOCKED_FINISH_REASONS = frozenset(
    {
        types.FinishReason.SAFETY,
        types.FinishReason.RECITATION,
        types.FinishReason.LANGUAGE,
        types.FinishReason.BLOCKLIST,
        types.FinishReason.PROHIBITED_CONTENT,
        types.FinishReason.SPII,
        types.FinishReason.IMAGE_SAFETY,
        types.FinishReason.IMAGE_PROHIBITED_CONTENT,
        types.FinishReason.IMAGE_OTHER,
        types.FinishReason.IMAGE_RECITATION,
        types.FinishReason.ESCALATION,
        types.FinishReason.PUP_LIMITED_DISABLED,
        types.FinishReason.MODEL_ARMOR,
    }
)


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
    function_calls: tuple[ParsedFunctionCall, ...]
    original_content: types.Content

    @property
    def function_call(self) -> ParsedFunctionCall | None:
        """Preserve the Step 4 single-call API and reject multiple calls."""
        if len(self.function_calls) > 1:
            raise UnsupportedFunctionCallError(
                "Gemini returned multiple function calls; only one is supported."
            )
        return self.function_calls[0] if self.function_calls else None


class GeminiResponseParser:
    """Distinguish text from function calls in Gemini's first candidate."""

    def parse(
        self,
        response: types.GenerateContentResponse,
    ) -> ParsedGeminiResponse:
        feedback = response.prompt_feedback
        if (
            feedback is not None
            and feedback.block_reason is not None
            and feedback.block_reason
            is not types.BlockedReason.BLOCKED_REASON_UNSPECIFIED
        ):
            raise GeminiResponseError(
                f"Gemini blocked the prompt ({feedback.block_reason.value})."
            )

        candidates = response.candidates
        if not candidates:
            raise GeminiResponseError("Gemini returned no candidate content.")

        candidate = candidates[0]
        finish_reason = candidate.finish_reason
        if finish_reason is not types.FinishReason.STOP:
            reason = finish_reason.value if finish_reason is not None else "missing"
            if finish_reason in _BLOCKED_FINISH_REASONS:
                raise GeminiResponseError(
                    f"Gemini blocked the candidate (finish reason: {reason})."
                )
            raise GeminiResponseError(
                f"Gemini returned an unusable candidate (finish reason: {reason})."
            )
        if candidate.content is None:
            raise GeminiResponseError("Gemini returned no candidate content.")

        original_content = candidate.content
        parts = original_content.parts or []
        calls = [
            part.function_call
            for part in parts
            if part.function_call is not None
        ]
        text_parts = [part for part in parts if part.text is not None]
        if calls and text_parts:
            raise UnsupportedFunctionCallError(
                "Gemini returned mixed text and function-call content."
            )
        if calls:
            parsed_calls: list[ParsedFunctionCall] = []
            for call in calls:
                if not call.name:
                    raise GeminiResponseError(
                        "Gemini returned a function call without a name."
                    )
                if call.will_continue or call.partial_args:
                    raise UnsupportedFunctionCallError(
                        "Gemini returned an incomplete or continuing function call."
                    )
                arguments = call.args or {}
                if not isinstance(arguments, Mapping):
                    raise GeminiResponseError(
                        "Gemini returned function arguments that are not an object."
                    )
                parsed_calls.append(
                    ParsedFunctionCall(
                        name=call.name,
                        arguments=dict(arguments),
                        call_id=call.id,
                    )
                )
            return ParsedGeminiResponse(
                text=None,
                function_calls=tuple(parsed_calls),
                original_content=original_content,
            )

        text = response.text
        if text is None:
            raise GeminiResponseError("Gemini returned neither text nor a function call.")
        return ParsedGeminiResponse(
            text=text,
            function_calls=(),
            original_content=original_content,
        )
