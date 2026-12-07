"""Datetime tool for retrieving the current date and time in an IANA timezone."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ._utils import error_response


def get_current_datetime(timezone: str | None = "UTC") -> dict[str, Any]:
    """Return the current date and time for a specified IANA timezone.

    Args:
        timezone: IANA timezone identifier (for example, ``Asia/Kolkata``,
            ``America/New_York``, or ``Europe/London``). Defaults to ``UTC``.

    Returns:
        A JSON-serializable dictionary containing ``ok``, ISO 8601 ``datetime``,
        and ``timezone`` on success, or ``ok: False`` and ``error`` on failure.
    """
    tz_name = "UTC" if timezone is None else timezone

    if not isinstance(tz_name, str) or not tz_name.strip():
        return error_response(
            "INVALID_TIMEZONE",
            "Parameter 'timezone' must be a non-empty IANA timezone identifier.",
        )

    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return error_response(
            "INVALID_TIMEZONE",
            f"Unknown or invalid IANA timezone '{tz_name}'.",
        )
    except Exception:
        return error_response(
            "DATETIME_ERROR",
            "Failed to resolve timezone data.",
        )

    try:
        now_iso = datetime.now(tz).isoformat(timespec="seconds")
    except Exception:
        return error_response(
            "DATETIME_ERROR",
            "Failed to retrieve the current date and time.",
        )

    return {
        "ok": True,
        "datetime": now_iso,
        "timezone": tz_name,
    }
