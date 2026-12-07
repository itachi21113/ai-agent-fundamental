# Step 3 — External Tool Environment Variables

The `get_weather` and `web_search` tools communicate with external APIs and read their credentials from environment variables (loaded automatically from `.env` via `python-dotenv` if present in the workspace).

## Required Variables

| Variable              | Used By      | External Service                          | Purpose                                         |
| --------------------- | ------------ | ----------------------------------------- | ----------------------------------------------- |
| `OPENWEATHER_API_KEY` | `get_weather`| OpenWeatherMap Current Weather Data API   | Authenticates weather lookup requests           |
| `TAVILY_API_KEY`      | `web_search` | Tavily Search API                         | Authenticates web search requests               |

## Setup

Add the following entries to your local `.env` file (never commit `.env` or real keys to version control):

```env
OPENWEATHER_API_KEY=your_openweathermap_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

## Behavior When Missing

- If `OPENWEATHER_API_KEY` is missing or empty, `get_weather` returns:
  `{"ok": false, "error": {"code": "WEATHER_SERVICE_UNAVAILABLE", "message": "..."}}`
- If `TAVILY_API_KEY` is missing or empty, `web_search` returns:
  `{"ok": false, "error": {"code": "SEARCH_SERVICE_UNAVAILABLE", "message": "..."}}`
- API keys are never included in tool responses or error messages.
