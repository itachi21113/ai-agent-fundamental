"""Shared validation, error-formatting, and HTTP helpers for step-3 tools."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request


@dataclass(frozen=True)
class HttpRequestError(Exception):
    """Sanitized HTTP or transport failure without exposing secrets or URLs."""

    kind: str  # "network" | "http" | "invalid_json"
    message: str
    status_code: int | None = None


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
    body_bytes: bytes | None = None
    req_headers = dict(headers or {})
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req = urllib_request.Request(
        url=url,
        data=body_bytes,
        headers=req_headers,
        method=method,
    )

    try:
        with urllib_request.urlopen(req, timeout=timeout) as response:
            raw_bytes = response.read()
    except urllib_error.HTTPError as exc:
        raise HttpRequestError(
            kind="http",
            status_code=exc.code,
            message=f"External API returned HTTP {exc.code}.",
        ) from None
    except (urllib_error.URLError, TimeoutError, OSError):
        raise HttpRequestError(
            kind="network",
            message="Failed to reach external service.",
        ) from None

    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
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
