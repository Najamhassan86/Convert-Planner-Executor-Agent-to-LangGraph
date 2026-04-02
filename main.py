from __future__ import annotations

import argparse
import json
from typing import Any

from graph import run_goal_sync


def format_results(final_state: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("Plan:")
    for step in final_state.get("plan", []):
        lines.append(
            f"  {step['step']}. {step['description']} "
            f"[tool={step.get('tool')}, args={step.get('args')}]"
        )

    lines.append("\nExecution Results:")
    for item in final_state.get("results", []):
        lines.append(f"  Step {item['step']}: {item['description']}")
        lines.append(f"    Tool: {item.get('tool')}")
        lines.append(f"    Output: {item.get('result')}")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Planner-Executor implemented with LangGraph and MCP tools."
    )
    parser.add_argument(
        "--goal",
        default=(
            "Plan an outdoor event for 150 people: calculate tables/chairs, "
            "find average ticket price, check weather, and summarize."
        ),
        help="User goal for the planner-executor graph.",
    )
    parser.add_argument(
        "--servers",
        default="math,search,weather",
        help="Comma-separated MCP servers to load (default: math,search,weather).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print final state as raw JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    servers = [part.strip() for part in args.servers.split(",") if part.strip()]
    final_state = run_goal_sync(args.goal, servers=servers)

    if args.json:
        print(json.dumps(final_state, indent=2))
        return
    print(format_results(final_state))


if __name__ == "__main__":
    main()
