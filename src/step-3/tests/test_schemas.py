"""Validation tests for the public tool input schemas."""

import math

import pytest
from pydantic import BaseModel, ValidationError

from schemas import (
    CalculatorInput,
    DateTimeInput,
    TemperatureInput,
    WeatherInput,
    WebSearchInput,
)


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (CalculatorInput, {"a": 10, "b": 5.0, "operation": "add"}),
        (DateTimeInput, {"timezone": "Asia/Kolkata"}),
        (TemperatureInput, {"value": 25, "from_unit": "C", "to_unit": "F"}),
        (WeatherInput, {"city": "Pune"}),
        (WeatherInput, {"latitude": 18.5, "longitude": 73.8}),
        (WebSearchInput, {"query": "AI agents", "max_results": 3}),
    ],
)
def test_schemas_accept_valid_inputs(
    model: type[BaseModel],
    data: dict[str, object],
) -> None:
    assert model.model_validate(data)
    assert model.model_json_schema()["properties"]


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (CalculatorInput, {"a": "10", "b": 5, "operation": "add"}),
        (CalculatorInput, {"a": 10, "b": 5, "operation": "power"}),
        (CalculatorInput, {"a": 10, "b": 5, "operation": "add", "extra": 1}),
        (CalculatorInput, {"a": 10, "operation": "add"}),
        (DateTimeInput, {"timezone": 3}),
        (DateTimeInput, {"timezone": "   "}),
        (TemperatureInput, {"value": True, "from_unit": "C", "to_unit": "F"}),
        (TemperatureInput, {"value": -274, "from_unit": "C", "to_unit": "K"}),
        (TemperatureInput, {"value": 10, "from_unit": "celsius", "to_unit": "F"}),
        (TemperatureInput, {"value": 10, "from_unit": "C"}),
        (WebSearchInput, {"query": "x", "max_results": 11}),
        (WebSearchInput, {"query": "x", "extra": False}),
        (WebSearchInput, {"query": 123}),
        (WebSearchInput, {"query": "   "}),
    ],
)
def test_schemas_reject_invalid_types_values_and_shapes(
    model: type[BaseModel],
    data: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(data)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"city": ""},
        {"city": "Pune", "latitude": 18.5, "longitude": 73.8},
        {"city": "Pune", "latitude": 18.5},
        {"latitude": 18.5},
        {"longitude": 73.8},
        {"latitude": -90.01, "longitude": 0},
        {"latitude": 0, "longitude": 180.01},
        {"latitude": math.inf, "longitude": 0},
    ],
)
def test_weather_rejects_invalid_locations(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        WeatherInput.model_validate(data)


@pytest.mark.parametrize(
    ("latitude", "longitude"),
    [(-90, -180), (0, 0), (90, 180)],
)
def test_weather_accepts_coordinate_boundaries(
    latitude: int,
    longitude: int,
) -> None:
    assert WeatherInput.model_validate(
        {"latitude": latitude, "longitude": longitude}
    )
