"""Run the Step 6 Pune-weather planning workflow with the existing Step 5 agent."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def _add_step_source_paths() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    source_paths = [
        repository_root / "src" / "step-3",
        repository_root / "src" / "step-4",
        repository_root / "src" / "step-5",
        repository_root / "src" / "step-6",
    ]
    sys.path[:0] = [
        str(path) for path in source_paths if str(path) not in sys.path
    ]


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running the application.")

    _add_step_source_paths()

    from agent import AgentController
    from execution.plan_executor import PlanExecutor
    from function_calling import (
        FunctionDispatcher,
        FunctionResponseFormatter,
        GeminiResponseParser,
    )
    from planning.planner import Planner
    from planning.replanner import Replanner
    from registry.register_tools import register_tools
    from executor import ToolExecutor
    from reflection.reflector import Reflector
    from tool_adapter import GeminiToolAdapter

    registry = register_tools()
    client = genai.Client(api_key=api_key)
    controller = AgentController(
        client=client,
        model="gemini-3.5-flash-lite",
        tool_adapter=GeminiToolAdapter(registry),
        parser=GeminiResponseParser(),
        dispatcher=FunctionDispatcher(ToolExecutor(registry)),
        formatter=FunctionResponseFormatter(),
        max_tool_calls=3,
    )
    objective = (
        "Research the weather conditions in Pune, identify the temperature, "
        "and explain whether the conditions are suitable for outdoor exercise."
    )
    plan = Planner(client, "gemini-3.5-flash-lite").create_plan(objective)
    summary = PlanExecutor(
        controller,
        Reflector(client, "gemini-3.5-flash-lite"),
        Replanner(client, "gemini-3.5-flash-lite"),
    ).execute(plan)

    print(summary.model_dump_json(indent=2))
    if not summary.all_tasks_completed:
        raise RuntimeError("The plan did not complete all tasks.")


if __name__ == "__main__":
    main()
