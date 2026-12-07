"""Shared validation, error-formatting, and HTTP helpers for step-3 tools."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class HttpRequestError(httpx.HTTPError):
    """Sanitized HTTP or transport failure without exposing secrets or URLs."""

    kind: str  # "network" | "timeout" | "http" | "invalid_json"
    message: str
    status_code: int | None = None

    def __post_init__(self) -> None:
        httpx.HTTPError.__init__(self, self.message)


def error_response(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build a standardized JSON-serializable tool error dictionary."""
    payload: dict[str, Any] = {
        "ok": False,
        **extra,
        "error": {
            "code": code,
            "message": message,
        },
    }
    return payload


def is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def request_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Perform an HTTP request and parse a JSON object response safely."""
    try:
        response = httpx.request(
            method,
            url,
            headers=headers,
            json=json_body,
            timeout=timeout,
        )
        response.raise_for_status()
    except httpx.TimeoutException:
        raise HttpRequestError(
            kind="timeout",
            message="External service request timed out.",
        ) from None
    except httpx.HTTPStatusError as exc:
        raise HttpRequestError(
            kind="http",
            status_code=exc.response.status_code,
            message=f"External API returned HTTP {exc.response.status_code}.",
        ) from None
    except httpx.RequestError:
        raise HttpRequestError(
            kind="network",
            message="Failed to reach external service.",
        ) from None

    try:
        decoded = response.json()
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HttpRequestError(
            kind="invalid_json",
            message="External service returned invalid JSON.",
        ) from None

    if not isinstance(decoded, dict):
        raise HttpRequestError(
            kind="invalid_json",
            message="External service returned an unexpected JSON structure.",
        )

    return decoded
