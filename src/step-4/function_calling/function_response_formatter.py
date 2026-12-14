"""Format executor results as Gemini function-response parts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from google.genai import types


class FunctionResponseFormatter:
    """Create SDK-native function responses while preserving call identity."""

    def format(
        self,
        function_name: str,
        result: Mapping[str, Any],
        call_id: str | None = None,
    ) -> types.Part:
        """Return a Gemini Part containing structured success or error data."""
        return types.Part.from_function_response(
            name=function_name,
            response=dict(result),
            id=call_id,
        )
