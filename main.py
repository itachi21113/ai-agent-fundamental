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
        root / "src" / "step-5",
    ]
    sys.path[:0] = [str(path) for path in paths if str(path) not in sys.path]


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running the application.")

    _add_step_source_paths()

    from agent import AgentController
    from executor import ToolExecutor
    from function_calling import (
        FunctionDispatcher,
        FunctionResponseFormatter,
        GeminiResponseParser,
    )
    from registry.register_tools import register_tools
    from tool_adapter import GeminiToolAdapter

    registry = register_tools()
    client = genai.Client(api_key=api_key)
    dispatcher = FunctionDispatcher(ToolExecutor(registry))
    controller = AgentController(
        client=client,
        model="gemini-3.5-flash-lite",
        tool_adapter=GeminiToolAdapter(registry),
        parser=GeminiResponseParser(),
        dispatcher=dispatcher,
        formatter=FunctionResponseFormatter(),
        max_tool_calls=9,
    )

    print("Starting the Step 5 sequential tool-calling demo...", flush=True)
    answer = controller.run(
        "What is the current weather in New York City, and what is the latest news headline?"
        "calculate the sum of 123 and 456, and then provide a brief summary of the latest news headline."
    )
    print(f"Final answer: {answer}")


if __name__ == "__main__":
    main()
