"""Unit tests for the get_current_datetime tool."""

import json
from datetime import datetime
from unittest.mock import patch

import pytest

from tools.datetime_tool import get_current_datetime


def test_get_current_datetime_default_utc() -> None:
    res = get_current_datetime()
    assert res["ok"] is True
    assert res["timezone"] == "UTC"
    parsed = datetime.fromisoformat(res["datetime"])
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0
    json.dumps(res, allow_nan=False)


def test_get_current_datetime_none_defaults_to_utc() -> None:
    res = get_current_datetime(timezone=None)
    assert res["ok"] is True
    assert res["timezone"] == "UTC"


@pytest.mark.parametrize(
    "tz_name",
    ["Asia/Kolkata", "America/New_York", "Europe/London", "UTC"],
)
def test_get_current_datetime_valid_timezones(tz_name: str) -> None:
    res = get_current_datetime(timezone=tz_name)
    assert res["ok"] is True
    assert res["timezone"] == tz_name
    parsed = datetime.fromisoformat(res["datetime"])
    assert parsed.tzinfo is not None
    json.dumps(res, allow_nan=False)


@pytest.mark.parametrize(
    "invalid_tz",
    ["", "   ", "Invalid/Zone", "Mars/Olympus_Mons", 123, "../UTC"],
)
def test_get_current_datetime_invalid_timezone(invalid_tz: object) -> None:
    res = get_current_datetime(timezone=invalid_tz)  # type: ignore[arg-type]
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_TIMEZONE"
    json.dumps(res, allow_nan=False)


def test_get_current_datetime_unexpected_runtime_error() -> None:
    with patch("tools.datetime_tool.datetime") as mock_dt:
        mock_dt.now.side_effect = RuntimeError("clock failure")
        res = get_current_datetime(timezone="UTC")

    assert res["ok"] is False
    assert res["error"]["code"] == "DATETIME_ERROR"
