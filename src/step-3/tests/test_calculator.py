"""Unit tests for the calculate tool."""

import json
import math

import pytest

from tools.calculator import calculate


def test_calculate_basic_operations() -> None:
    assert calculate(a=20, b=5, operation="add") == {"ok": True, "result": 25}
    assert calculate(a=20, b=5, operation="subtract") == {"ok": True, "result": 15}
    assert calculate(a=20, b=5, operation="multiply") == {"ok": True, "result": 100}
    assert calculate(a=20, b=5, operation="divide") == {"ok": True, "result": 4.0}


def test_calculate_floats_and_negative_numbers() -> None:
    res = calculate(a=-7.5, b=2.5, operation="divide")
    assert res == {"ok": True, "result": -3.0}
    json.dumps(res, allow_nan=False)


def test_calculate_boundary_zero_dividend() -> None:
    assert calculate(a=0, b=5, operation="divide") == {"ok": True, "result": 0.0}
    assert calculate(a=0, b=0, operation="add") == {"ok": True, "result": 0}


def test_calculate_division_by_zero() -> None:
    for zero in (0, 0.0, -0.0):
        res = calculate(a=10, b=zero, operation="divide")
        assert res["ok"] is False
        assert res["result"] is None
        assert res["error"]["code"] == "DIVISION_BY_ZERO"
        json.dumps(res, allow_nan=False)


def test_calculate_missing_required_parameters() -> None:
    for kwargs in (
        {},
        {"a": 1, "b": 2},
        {"a": 1, "operation": "add"},
        {"b": 2, "operation": "add"},
        {"a": None, "b": 2, "operation": "add"},
    ):
        res = calculate(**kwargs)
        assert res["ok"] is False
        assert res["result"] is None
        assert res["error"]["code"] == "INVALID_INPUT"


@pytest.mark.parametrize(
    ("a", "b", "operation"),
    [
        ("5", 2, "add"),
        (5, "2", "add"),
        (True, 2, "add"),
        (5, False, "multiply"),
        (math.nan, 2, "add"),
        (5, math.inf, "subtract"),
        (5, 2, ""),
        (5, 2, "   "),
        (5, 2, 123),
    ],
)
def test_calculate_invalid_inputs(a: object, b: object, operation: object) -> None:
    res = calculate(a=a, b=b, operation=operation)  # type: ignore[arg-type]
    assert res["ok"] is False
    assert res["result"] is None
    assert res["error"]["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("operation", ["power", "modulo", "ADD", "sqrt"])
def test_calculate_unsupported_operation(operation: str) -> None:
    res = calculate(a=5, b=2, operation=operation)
    assert res["ok"] is False
    assert res["result"] is None
    assert res["error"]["code"] == "UNSUPPORTED_OPERATION"


def test_calculate_overflow_returns_error() -> None:
    res = calculate(a=1e308, b=1e10, operation="multiply")
    assert res["ok"] is False
    assert res["result"] is None
    assert res["error"]["code"] == "INVALID_INPUT"
