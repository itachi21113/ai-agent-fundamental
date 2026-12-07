"""Unit tests for the convert_temperature tool."""

import json
import math

import pytest

from tools.temperature_converter import convert_temperature


def test_convert_temperature_valid_conversions() -> None:
    assert convert_temperature(value=25, from_unit="C", to_unit="F") == {
        "ok": True,
        "original_value": 25,
        "from_unit": "C",
        "converted_value": 77,
        "to_unit": "F",
    }
    assert convert_temperature(value=32, from_unit="F", to_unit="C") == {
        "ok": True,
        "original_value": 32,
        "from_unit": "F",
        "converted_value": 0,
        "to_unit": "C",
    }
    assert convert_temperature(value=0, from_unit="C", to_unit="K") == {
        "ok": True,
        "original_value": 0,
        "from_unit": "C",
        "converted_value": 273.15,
        "to_unit": "K",
    }
    assert convert_temperature(value=300, from_unit="K", to_unit="C") == {
        "ok": True,
        "original_value": 300,
        "from_unit": "K",
        "converted_value": 26.85,
        "to_unit": "C",
    }


def test_convert_temperature_same_unit() -> None:
    res = convert_temperature(value=100, from_unit="C", to_unit="C")
    assert res == {
        "ok": True,
        "original_value": 100,
        "from_unit": "C",
        "converted_value": 100,
        "to_unit": "C",
    }
    json.dumps(res, allow_nan=False)


def test_convert_temperature_absolute_zero_boundary() -> None:
    res_c = convert_temperature(value=-273.15, from_unit="C", to_unit="K")
    assert res_c["ok"] is True
    assert res_c["converted_value"] == 0

    res_k = convert_temperature(value=0, from_unit="K", to_unit="C")
    assert res_k["ok"] is True
    assert res_k["converted_value"] == -273.15

    res_f = convert_temperature(value=-459.67, from_unit="F", to_unit="K")
    assert res_f["ok"] is True
    assert res_f["converted_value"] == 0


@pytest.mark.parametrize(
    ("value", "from_unit"),
    [
        (-273.16, "C"),
        (-459.68, "F"),
        (-0.01, "K"),
    ],
)
def test_convert_temperature_below_absolute_zero(value: float, from_unit: str) -> None:
    res = convert_temperature(value=value, from_unit=from_unit, to_unit="K")
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_TEMPERATURE"
    json.dumps(res, allow_nan=False)


def test_convert_temperature_missing_required_parameters() -> None:
    for kwargs in (
        {},
        {"value": 25, "from_unit": "C"},
        {"value": 25, "to_unit": "F"},
        {"from_unit": "C", "to_unit": "F"},
        {"value": None, "from_unit": "C", "to_unit": "F"},
    ):
        res = convert_temperature(**kwargs)
        assert res["ok"] is False
        assert res["error"]["code"] == "INVALID_INPUT"


@pytest.mark.parametrize(
    ("value", "from_unit", "to_unit"),
    [
        ("25", "C", "F"),
        (True, "C", "F"),
        (math.nan, "C", "F"),
        (math.inf, "C", "F"),
        (25, "", "F"),
        (25, "C", "   "),
        (25, 1, "F"),
    ],
)
def test_convert_temperature_invalid_inputs(
    value: object, from_unit: object, to_unit: object
) -> None:
    res = convert_temperature(
        value=value,  # type: ignore[arg-type]
        from_unit=from_unit,  # type: ignore[arg-type]
        to_unit=to_unit,  # type: ignore[arg-type]
    )
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_INPUT"


@pytest.mark.parametrize(
    ("from_unit", "to_unit"),
    [
        ("X", "C"),
        ("C", "X"),
        ("Celsius", "F"),
        ("c", "f"),
    ],
)
def test_convert_temperature_unsupported_unit(from_unit: str, to_unit: str) -> None:
    res = convert_temperature(value=25, from_unit=from_unit, to_unit=to_unit)
    assert res["ok"] is False
    assert res["error"]["code"] == "UNSUPPORTED_UNIT"
