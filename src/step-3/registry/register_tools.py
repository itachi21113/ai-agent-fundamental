"""Bind the five Step 3 tool implementations to their input schemas."""

from schemas import (
    CalculatorInput,
    DateTimeInput,
    TemperatureInput,
    WeatherInput,
    WebSearchInput,
)
from tools import (
    calculate,
    convert_temperature,
    get_current_datetime,
    get_weather,
    web_search,
)

from .tool_registry import ToolRegistry


def register_tools(registry: ToolRegistry | None = None) -> ToolRegistry:
    """Register all built-in tools in a supplied or new registry."""
    target = registry if registry is not None else ToolRegistry()
    target.register(
        "calculate",
        "Perform basic arithmetic on two finite numbers.",
        CalculatorInput,
        calculate,
    )
    target.register(
        "get_current_datetime",
        "Get the current date and time in an IANA timezone.",
        DateTimeInput,
        get_current_datetime,
    )
    target.register(
        "convert_temperature",
        "Convert a temperature between Celsius, Fahrenheit, and Kelvin.",
        TemperatureInput,
        convert_temperature,
    )
    target.register(
        "get_weather",
        "Retrieve current weather by city or geographic coordinates.",
        WeatherInput,
        get_weather,
    )
    target.register(
        "web_search",
        "Search the web and return relevant results.",
        WebSearchInput,
        web_search,
    )
    return target


tool_registry = register_tools()
