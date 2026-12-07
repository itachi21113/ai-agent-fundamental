# Step 3 — Session 4: Executor and Testing

`ToolExecutor` takes a registry, validates argument objects with the registered Pydantic model, and calls the registered function. The executor has no tool-specific dispatch branches. Successful results use:

```json
{
  "ok": true,
  "tool": "calculate",
  "result": {
    "ok": true,
    "result": 25
  }
}
```

Failures use `ok: false`, the tool name, and a structured error containing a stable category code and safe message. Categories include unknown tool, invalid argument object, schema validation, tool failure, external API failure, timeout, and unexpected internal error. Validation output omits submitted values; exception details and stack traces are not returned to callers.

`uv run pytest` runs the Step 3 suite. External weather and search calls are mocked. `tests/test_executor.py` also registers and runs a sixth test tool using the same public registry interface to verify extensibility.
