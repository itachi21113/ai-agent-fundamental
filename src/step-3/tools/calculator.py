"""Calculator tool for basic arithmetic operations."""

from __future__ import annotations

import math
from typing import Any

from ._utils import error_response, is_valid_number

_SUPPORTED_OPERATIONS = frozenset({"add", "subtract", "multiply", "divide"})


def calculate(
    a: int | float | None = None,
    b: int | float | None = None,
    operation: str | None = None,
) -> dict[str, Any]:
    """Perform basic arithmetic operations on two numerical operands.

    Supported operations are ``add``, ``subtract``, ``multiply``, and ``divide``.
    Does not accept arbitrary expressions or execute user-provided code.

    Args:
        a: First numeric operand.
        b: Second numeric operand.
        operation: Arithmetic operation name (``add``, ``subtract``,
            ``multiply``, or ``divide``).

    Returns:
        A JSON-serializable dictionary with ``ok`` and ``result`` on success, or
        ``ok: False``, ``result: None``, and an ``error`` object on failure.
    """
    if a is None or b is None or operation is None:
        return error_response(
            "INVALID_INPUT",
            "Parameters 'a', 'b', and 'operation' are required.",
            result=None,
        )

    if not is_valid_number(a) or not is_valid_number(b):
        return error_response(
            "INVALID_INPUT",
            "Operands 'a' and 'b' must be finite numbers.",
            result=None,
        )

    if not isinstance(operation, str) or not operation.strip():
        return error_response(
            "INVALID_INPUT",
            "Parameter 'operation' must be a non-empty string.",
            result=None,
        )

    if operation not in _SUPPORTED_OPERATIONS:
        return error_response(
            "UNSUPPORTED_OPERATION",
            f"Unsupported operation '{operation}'. Supported operations: add, subtract, multiply, divide.",
            result=None,
        )

    if operation == "divide" and b == 0:
        return error_response(
            "DIVISION_BY_ZERO",
            "Cannot divide by zero.",
            result=None,
        )

    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    else:
        result = a / b

    if not math.isfinite(result):
        return error_response(
            "INVALID_INPUT",
            "Calculation result is out of finite numeric range.",
            result=None,
        )

    return {
        "ok": True,
        "result": result,
    }
