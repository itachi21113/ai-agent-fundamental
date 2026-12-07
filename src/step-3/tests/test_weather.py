"""Unit tests for the get_weather tool with mocked external API calls."""

import json
from unittest.mock import patch

import pytest

from tools._utils import HttpRequestError
from tools.weather import get_weather

_SAMPLE_WEATHER_PAYLOAD = {
    "name": "Pune",
    "main": {
        "temp": 28.5,
        "feels_like": 30.1,
        "humidity": 65,
    },
    "wind": {
        "speed": 12.4,
    },
    "weather": [
        {"description": "partly cloudy"},
    ],
}


def test_get_weather_by_city_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "secret-weather-key")

    with patch("tools.weather.request_json", return_value=_SAMPLE_WEATHER_PAYLOAD) as mock_req:
        res = get_weather(city="Pune")

    assert res == {
        "ok": True,
        "location": "Pune",
        "temperature": 28.5,
        "feels_like": 30.1,
        "humidity": 65,
        "wind_speed": 12.4,
        "conditions": "Partly cloudy",
        "units": "metric",
    }
    called_url = mock_req.call_args.args[0]
    assert "q=Pune" in called_url
    assert "units=metric" in called_url
    json.dumps(res, allow_nan=False)


def test_get_weather_by_coordinates_imperial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "secret-weather-key")
    payload = {**_SAMPLE_WEATHER_PAYLOAD, "name": ""}

    with patch("tools.weather.request_json", return_value=payload) as mock_req:
        res = get_weather(latitude=18.5204, longitude=73.8567, units="imperial")

    assert res["ok"] is True
    assert res["units"] == "imperial"
    assert res["location"] == "18.5204, 73.8567"
    called_url = mock_req.call_args.args[0]
    assert "lat=18.5204" in called_url
    assert "lon=73.8567" in called_url
    assert "units=imperial" in called_url


@pytest.mark.parametrize(
    ("latitude", "longitude"),
    [(-90, -180), (90, 180), (0, 0)],
)
def test_get_weather_coordinate_boundaries_valid(
    monkeypatch: pytest.MonkeyPatch, latitude: float, longitude: float
) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "secret-weather-key")

    with patch("tools.weather.request_json", return_value=_SAMPLE_WEATHER_PAYLOAD):
        res = get_weather(latitude=latitude, longitude=longitude)

    assert res["ok"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"city": ""},
        {"city": "   "},
        {"city": 123},
        {"city": "Pune", "latitude": 18.52, "longitude": 73.85},
        {"city": "Pune", "latitude": 18.52},
        {"latitude": 18.52},
        {"longitude": 73.85},
        {"latitude": -90.1, "longitude": 0},
        {"latitude": 90.1, "longitude": 0},
        {"latitude": 0, "longitude": -180.1},
        {"latitude": 0, "longitude": 180.1},
        {"latitude": True, "longitude": 0},
        {"latitude": float("nan"), "longitude": 0},
    ],
)
def test_get_weather_invalid_location(kwargs: dict[str, object]) -> None:
    res = get_weather(**kwargs)  # type: ignore[arg-type]
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_LOCATION"
    json.dumps(res, allow_nan=False)


@pytest.mark.parametrize("units", ["kelvin", "standard", "", 123])
def test_get_weather_invalid_units(units: object) -> None:
    res = get_weather(city="Pune", units=units)  # type: ignore[arg-type]
    assert res["ok"] is False
    assert res["error"]["code"] == "INVALID_UNITS"


def test_get_weather_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    res = get_weather(city="Pune")
    assert res["ok"] is False
    assert res["error"]["code"] == "WEATHER_SERVICE_UNAVAILABLE"


def test_get_weather_location_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "secret-weather-key")
    err = HttpRequestError(kind="http", status_code=404, message="External API returned HTTP 404.")

    with patch("tools.weather.request_json", side_effect=err):
        res = get_weather(city="Atlantis")

    assert res["ok"] is False
    assert res["error"]["code"] == "LOCATION_NOT_FOUND"
    assert "secret-weather-key" not in json.dumps(res)


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (HttpRequestError(kind="network", message="timeout"), "WEATHER_SERVICE_UNAVAILABLE"),
        (HttpRequestError(kind="http", status_code=503, message="503"), "WEATHER_SERVICE_UNAVAILABLE"),
        (HttpRequestError(kind="http", status_code=429, message="429"), "WEATHER_SERVICE_UNAVAILABLE"),
        (HttpRequestError(kind="http", status_code=401, message="401"), "WEATHER_API_ERROR"),
        (HttpRequestError(kind="invalid_json", message="bad json"), "WEATHER_API_ERROR"),
    ],
)
def test_get_weather_api_failures_never_expose_key(
    monkeypatch: pytest.MonkeyPatch, exc: HttpRequestError, expected_code: str
) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "secret-weather-key")

    with patch("tools.weather.request_json", side_effect=exc):
        res = get_weather(city="Pune")

    assert res["ok"] is False
    assert res["error"]["code"] == expected_code
    assert "secret-weather-key" not in json.dumps(res)


def test_get_weather_malformed_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENWEATHER_API_KEY", "secret-weather-key")

    with patch("tools.weather.request_json", return_value={"unexpected": "shape"}):
        res = get_weather(city="Pune")

    assert res["ok"] is False
    assert res["error"]["code"] == "WEATHER_API_ERROR"
