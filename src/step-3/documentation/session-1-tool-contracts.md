# Step 3 — Session 1: Tool Contracts

## Objective

Define clear interfaces for five tools that will eventually be exposed to an LLM.

Every tool must have:

- A descriptive name.
- A clear description.
- Explicit parameters and types.
- Required and optional arguments.
- A predictable return structure.
- Defined error behavior.

All tool results must be JSON-serializable.

---

# 1. calculate

### Description

Performs basic arithmetic operations on two numerical operands.

Use this tool whenever the agent needs a mathematical calculation.

Do not accept arbitrary Python expressions or execute user-provided code.

### Parameters

| Parameter | Type   | Required | Description          |
| --------- | ------ | -------- | -------------------- |
| a         | number | Yes      | First operand        |
| b         | number | Yes      | Second operand       |
| operation | string | Yes      | Arithmetic operation |

### Supported operations

- `add`
- `subtract`
- `multiply`
- `divide`

### Expected return

Success:

```json
{
  "ok": true,
  "result": 25
}
```

Failure:

```json
{
  "ok": false,
  "result": null,
  "error": {
    "code": "DIVISION_BY_ZERO",
    "message": "Cannot divide by zero."
  }
}
```

### Possible errors

- `INVALID_INPUT`
- `UNSUPPORTED_OPERATION`
- `DIVISION_BY_ZERO`

---

# 2. get_current_datetime

### Description

Returns the current date and time for a specified timezone.

Use this tool when the agent needs current temporal information.

### Parameters

| Parameter | Type   | Required | Description                                |
| --------- | ------ | -------- | ------------------------------------------ |
| timezone  | string | No       | IANA timezone identifier. Defaults to UTC. |

Examples:

- `Asia/Kolkata`
- `America/New_York`
- `Europe/London`

### Expected return

```json
{
  "ok": true,
  "datetime": "2026-12-07T18:30:00+05:30",
  "timezone": "Asia/Kolkata"
}
```

### Possible errors

- `INVALID_TIMEZONE`
- `DATETIME_ERROR`

---

# 3. convert_temperature

### Description

Converts a temperature value between Celsius, Fahrenheit, and Kelvin.

Use this tool whenever the agent needs temperature unit conversion.

### Parameters

| Parameter | Type   | Required | Description       |
| --------- | ------ | -------- | ----------------- |
| value     | number | Yes      | Temperature value |
| from_unit | string | Yes      | Source unit       |
| to_unit   | string | Yes      | Destination unit  |

### Supported units

- `C`
- `F`
- `K`

### Expected return

```json
{
  "ok": true,
  "original_value": 25,
  "from_unit": "C",
  "converted_value": 77,
  "to_unit": "F"
}
```

### Possible errors

- `INVALID_INPUT`
- `UNSUPPORTED_UNIT`
- `INVALID_TEMPERATURE`

---

# 4. get_weather

### Description

Retrieves current weather information for a specified geographic location.

Use this tool when the agent needs current weather conditions.

The location must be specified using either:

- A city name.
- Latitude and longitude.

Exactly one location method must be supplied.

### Parameters

| Parameter | Type   | Required    | Description                                   |
| --------- | ------ | ----------- | --------------------------------------------- |
| city      | string | Conditional | City name                                     |
| latitude  | number | Conditional | Geographic latitude                           |
| longitude | number | Conditional | Geographic longitude                          |
| units     | string | No          | `metric` or `imperial`. Defaults to `metric`. |

### Expected return

```json
{
  "ok": true,
  "location": "Pune",
  "temperature": 28.5,
  "feels_like": 30.1,
  "humidity": 65,
  "wind_speed": 12.4,
  "conditions": "Partly cloudy",
  "units": "metric"
}
```

### Possible errors

- `INVALID_LOCATION`
- `LOCATION_NOT_FOUND`
- `INVALID_UNITS`
- `WEATHER_SERVICE_UNAVAILABLE`
- `WEATHER_API_ERROR`

---

# 5. web_search

### Description

Searches the internet for relevant information and returns a list of search results.

Use this tool when the agent needs external information that is not available in its existing context.

### Parameters

| Parameter   | Type    | Required | Description                                           |
| ----------- | ------- | -------- | ----------------------------------------------------- |
| query       | string  | Yes      | Search query                                          |
| max_results | integer | No       | Maximum number of results. Defaults to 5; maximum 10. |

### Expected return

```json
{
  "ok": true,
  "query": "Latest developments in AI agents",
  "results": [
    {
      "title": "Example article",
      "url": "https://example.com/article",
      "snippet": "A short description of the article."
    }
  ],
  "total_results": 1
}
```

### Possible errors

- `INVALID_QUERY`
- `INVALID_MAX_RESULTS`
- `SEARCH_SERVICE_UNAVAILABLE`
- `SEARCH_API_ERROR`

---

# Common Tool Design Rules

1. Every tool must have a descriptive name and docstring.
2. Every parameter must have an explicit type.
3. Inputs must be validated before execution.
4. Every tool must return JSON-serializable data.
5. Errors must be returned in a predictable structure.
6. Never expose API keys or secrets in tool outputs.
7. External API failures must not crash the agent.
8. Tools must have a single, clearly defined responsibility.

## Standard Error Structure

All tools should use this structure when an operation fails:

```json
{
  "ok": false,
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable explanation."
  }
}
```

## Completion Criteria

All five tool contracts must be sufficiently clear that a developer can implement them without guessing:

- What the tool does.
- What arguments it accepts.
- What arguments are required.
- What output it returns.
- How errors are communicated.
