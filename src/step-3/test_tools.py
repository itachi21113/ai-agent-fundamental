
from tools import (
    calculate,
    get_current_datetime,
    convert_temperature,
    get_weather,
    web_search,
)

# 1. Calculator
print("\n--- CALCULATOR ---")
print(calculate(a=20, b=5, operation="multiply"))

# 2. DateTime
print("\n--- DATETIME ---")
print(get_current_datetime(timezone="Asia/Kolkata"))

# 3. Temperature Converter
print("\n--- TEMPERATURE ---")
print(convert_temperature(
    value=25,
    from_unit="C",
    to_unit="F"
))

# 4. Weather
print("\n--- WEATHER ---")
print(get_weather(city="Pune"))

# 5. Web Search
print("\n--- WEB SEARCH ---")
print(web_search(query="Latest AI agent developments"))
