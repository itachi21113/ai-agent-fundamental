"""Temperature conversion tool for Celsius, Fahrenheit, and Kelvin."""

from __future__ import annotations

import math
from typing import Any

from ._utils import error_response, is_valid_number

_ABSOLUTE_ZERO: dict[str, float] = {
    "C": -273.15,
    "F": -459.67,
    "K": 0.0,
}

_SUPPORTED_UNITS = frozenset(_ABSOLUTE_ZERO.keys())


def _to_celsius(value: float, unit: str) -> float:
    if unit == "C":
        return float(value)
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    return value - 273.15


def _from_celsius(celsius: float, unit: str) -> float:
    if unit == "C":
        return celsius
    if unit == "F":
        return celsius * 9.0 / 5.0 + 32.0
    return celsius + 273.15


def _normalize_number(value: float) -> int | float:
    rounded = round(value, 6)
    if rounded == 0:
        return 0
    if rounded.is_integer():
        return int(rounded)
    return rounded


def convert_temperature(
    value: int | float | None = None,
    from_unit: str | None = None,
    to_unit: str | None = None,
) -> dict[str, Any]:
    """Convert a temperature value between Celsius (C), Fahrenheit (F), and Kelvin (K).

    Args:
        value: Numeric temperature value to convert.
        from_unit: Source temperature unit (``C``, ``F``, or ``K``).
        to_unit: Destination temperature unit (``C``, ``F``, or ``K``).

    Returns:
        A JSON-serializable dictionary with ``ok``, ``original_value``,
        ``from_unit``, ``converted_value``, and ``to_unit`` on success, or
        ``ok: False`` and ``error`` on failure.
    """
    if value is None or from_unit is None or to_unit is None:
        return error_response(
            "INVALID_INPUT",
            "Parameters 'value', 'from_unit', and 'to_unit' are required.",
        )

    if not is_valid_number(value):
        return error_response(
            "INVALID_INPUT",
            "Parameter 'value' must be a finite number.",
        )

    if (
        not isinstance(from_unit, str)
        or not from_unit.strip()
        or not isinstance(to_unit, str)
        or not to_unit.strip()
    ):
        return error_response(
            "INVALID_INPUT",
            "Parameters 'from_unit' and 'to_unit' must be non-empty strings.",
        )

    if from_unit not in _SUPPORTED_UNITS or to_unit not in _SUPPORTED_UNITS:
        return error_response(
            "UNSUPPORTED_UNIT",
            "Unsupported temperature unit. Supported units are: C, F, K.",
        )

    if value < _ABSOLUTE_ZERO[from_unit]:
        return error_response(
            "INVALID_TEMPERATURE",
            f"Temperature {value} {from_unit} is below absolute zero ({_ABSOLUTE_ZERO[from_unit]} {from_unit}).",
        )

    if from_unit == to_unit:
        converted_value: int | float = 0 if value == 0 else value
    else:
        celsius = _to_celsius(float(value), from_unit)
        converted = _from_celsius(celsius, to_unit)
        if not math.isfinite(converted):
            return error_response(
                "INVALID_INPUT",
                "Converted temperature is out of finite numeric range.",
            )
        converted_value = _normalize_number(converted)

    return {
        "ok": True,
        "original_value": value,
        "from_unit": from_unit,
        "converted_value": converted_value,
        "to_unit": to_unit,
    }
