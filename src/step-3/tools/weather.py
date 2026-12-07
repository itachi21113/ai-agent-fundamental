"""Weather tool backed by the OpenWeatherMap Current Weather Data API."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlencode

from dotenv import load_dotenv

from ._utils import HttpRequestError, error_response, is_valid_number, request_json

load_dotenv()

_OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
_SUPPORTED_UNITS = frozenset({"metric", "imperial"})
_REQUEST_TIMEOUT_SECONDS = 10.0


def _validate_location(
    city: str | None,
    latitude: int | float | None,
    longitude: int | float | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate mutually exclusive location parameters and build query params."""
    has_city = city is not None
    has_lat = latitude is not None
    has_lon = longitude is not None

    if has_city and (has_lat or has_lon):
        return None, error_response(
            "INVALID_LOCATION",
            "Supply either 'city' or both 'latitude' and 'longitude', not both.",
        )

    if not has_city and not has_lat and not has_lon:
        return None, error_response(
            "INVALID_LOCATION",
            "Location is required: provide either 'city' or both 'latitude' and 'longitude'.",
        )

    if has_city:
        if not isinstance(city, str) or not city.strip():
            return None, error_response(
                "INVALID_LOCATION",
                "Parameter 'city' must be a non-empty string.",
            )
        return {"q": city.strip()}, None

    if not (has_lat and has_lon):
        return None, error_response(
            "INVALID_LOCATION",
            "Both 'latitude' and 'longitude' must be provided together.",
        )

    if not is_valid_number(latitude) or not is_valid_number(longitude):
        return None, error_response(
            "INVALID_LOCATION",
            "Parameters 'latitude' and 'longitude' must be finite numbers.",
        )

    if not (-90 <= latitude <= 90) or not (-180 <= longitude <= 180):
        return None, error_response(
            "INVALID_LOCATION",
            "Latitude must be between -90 and 90, and longitude must be between -180 and 180.",
        )

    return {"lat": latitude, "lon": longitude}, None


def _map_http_error(exc: HttpRequestError) -> dict[str, Any]:
    if exc.kind in {"network", "timeout"}:
        return error_response(
            "WEATHER_SERVICE_UNAVAILABLE",
            "Weather service is currently unavailable.",
        )

    if exc.kind == "http":
        if exc.status_code == 404:
            return error_response(
                "LOCATION_NOT_FOUND",
                "The requested location could not be found.",
            )
        if exc.status_code == 429 or (exc.status_code is not None and exc.status_code >= 500):
            return error_response(
                "WEATHER_SERVICE_UNAVAILABLE",
                "Weather service is temporarily unavailable.",
            )
        if exc.status_code in (401, 403):
            return error_response(
                "WEATHER_API_ERROR",
                "Weather service authentication failed.",
            )
        return error_response(
            "WEATHER_API_ERROR",
            f"Weather API rejected the request (HTTP {exc.status_code}).",
        )

    return error_response(
        "WEATHER_API_ERROR",
        "Weather API returned an unreadable response.",
    )


def get_weather(
    city: str | None = None,
    latitude: int | float | None = None,
    longitude: int | float | None = None,
    units: str = "metric",
) -> dict[str, Any]:
    """Retrieve current weather conditions for a geographic location.

    Supply either ``city`` OR both ``latitude`` and ``longitude`` (never both).
    Requires the ``OPENWEATHER_API_KEY`` environment variable.

    Args:
        city: City name (for example, ``Pune`` or ``London``).
        latitude: Geographic latitude in ``[-90, 90]``.
        longitude: Geographic longitude in ``[-180, 180]``.
        units: Measurement system (``metric`` or ``imperial``). Defaults to ``metric``.

    Returns:
        A JSON-serializable dictionary with weather fields on success, or
        ``ok: False`` and ``error`` on failure.
    """
    location_params, location_error = _validate_location(city, latitude, longitude)
    if location_error is not None:
        return location_error

    if not isinstance(units, str) or units not in _SUPPORTED_UNITS:
        return error_response(
            "INVALID_UNITS",
            "Parameter 'units' must be 'metric' or 'imperial'.",
        )

    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        return error_response(
            "WEATHER_SERVICE_UNAVAILABLE",
            "Weather service is not configured. Missing OPENWEATHER_API_KEY environment variable.",
        )

    assert location_params is not None
    query_params = {**location_params, "appid": api_key, "units": units}
    url = f"{_OPENWEATHER_URL}?{urlencode(query_params)}"

    try:
        data = request_json(url, method="GET", timeout=_REQUEST_TIMEOUT_SECONDS)
    except HttpRequestError as exc:
        return _map_http_error(exc)
    except Exception:
        return error_response(
            "WEATHER_SERVICE_UNAVAILABLE",
            "Weather service request failed unexpectedly.",
        )

    try:
        main = data["main"]
        weather_items = data["weather"]
        if not isinstance(main, dict) or not isinstance(weather_items, list) or not weather_items:
            raise KeyError("weather")

        wind = data.get("wind") if isinstance(data.get("wind"), dict) else {}
        temperature = main["temp"]
        feels_like = main["feels_like"]
        humidity = main["humidity"]
        wind_speed = wind.get("speed", 0)
        description = str(weather_items[0].get("description", "")).strip()
        conditions = description.capitalize() if description else "Unknown"

        if not (
            is_valid_number(temperature)
            and is_valid_number(feels_like)
            and is_valid_number(humidity)
            and is_valid_number(wind_speed)
        ):
            raise ValueError("Non-numeric weather field")

        location_name = str(data.get("name") or "").strip()
        if not location_name:
            location_name = city.strip() if city is not None else f"{latitude}, {longitude}"
    except (KeyError, IndexError, TypeError, ValueError):
        return error_response(
            "WEATHER_API_ERROR",
            "Weather API returned an incomplete or unexpected payload.",
        )

    return {
        "ok": True,
        "location": location_name,
        "temperature": temperature,
        "feels_like": feels_like,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "conditions": conditions,
        "units": units,
    }
