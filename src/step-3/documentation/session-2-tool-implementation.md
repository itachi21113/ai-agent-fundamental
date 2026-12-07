# Step 3 — Session 2: Tool Implementations

The five tools in `tools/` remain standalone Python functions. Their existing argument names, success dictionaries, and tool-level error dictionaries are preserved so they remain independently usable and testable.

External HTTP traffic is centralized in `tools/_utils.py` and uses synchronous HTTPX. Requests have explicit per-tool timeouts; transport, timeout, HTTP status, and invalid-JSON failures are converted to sanitized `HttpRequestError` instances. The weather and search functions map those failures to their existing public error codes. API credentials are read from the environment and are not included in tool responses.

Weather accepts either a non-empty city or a complete latitude/longitude pair, with coordinates bounded to their valid geographic ranges. Web search is limited to 1–10 results.

## Verification

The existing tests under `tests/` mock the weather and search request helper. They do not require live services or credentials.
