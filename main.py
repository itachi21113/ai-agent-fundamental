import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def _add_step_source_paths() -> None:
    root = Path(__file__).resolve().parent
    paths = [
        root / "src" / "step-3",
        root / "src" / "step-4",
    ]
    sys.path[:0] = [str(path) for path in paths if str(path) not in sys.path]


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running the application.")

    _add_step_source_paths()

    from executor import ToolExecutor
    from function_calling import (
        FunctionDispatcher,
        ManualFunctionCallingOrchestrator,
    )
    from registry.register_tools import register_tools
    from tool_adapter import GeminiToolAdapter

    registry = register_tools()
    client = genai.Client(api_key=api_key)
    orchestrator = ManualFunctionCallingOrchestrator(
        client=client,
        model="gemini-3.5-flash-lite",
        tool_adapter=GeminiToolAdapter(registry),
        dispatcher=FunctionDispatcher(ToolExecutor(registry)),
    )
    print("Sending request to Gemini...", flush=True)
    answer = orchestrator.run(
        "search for information about Python programming. "
        "Use the search tool."
    )
    print(answer)


if __name__ == "__main__":
    main()
