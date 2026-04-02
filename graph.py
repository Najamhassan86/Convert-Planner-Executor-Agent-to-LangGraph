from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph


class PlanStep(TypedDict):
    step: int
    description: str
    tool: str | None
    args: dict[str, Any] | None


class StepResult(TypedDict):
    step: int
    description: str
    tool: str | None
    args: dict[str, Any] | None
    result: str


class AgentState(TypedDict):
    goal: str
    plan: list[PlanStep]
    current_step: int
    results: list[StepResult]


PLAN_PROMPT = """Break the user goal into an ordered JSON list of steps.
Each step MUST follow this EXACT schema:
{{"step": int, "description": str, "tool": str or null, "args": dict or null}}

Rules:
- Execute one step per iteration.
- Use tool names only from this list:
{tool_catalog}
- For non-tool synthesis steps, use null for tool and args.
- Return ONLY a valid JSON array.
"""


@dataclass
class LocalFallbackLLM:
    """Deterministic fallback used when no external LLM is configured."""

    def invoke(self, messages: list[Any]) -> Any:
        system_text = _message_text(messages[0]) if messages else ""
        user_text = _message_text(messages[-1]) if messages else ""
        if "Return ONLY a valid JSON array" in system_text:
            # Return a minimal valid plan if planner parsing falls back to LLM output.
            plan = [
                {
                    "step": 1,
                    "description": f"Research information needed for: {user_text}",
                    "tool": "search_web",
                    "args": {"query": user_text},
                },
                {
                    "step": 2,
                    "description": "Summarize findings clearly for the user goal.",
                    "tool": None,
                    "args": None,
                },
            ]
            return type("Response", (), {"content": json.dumps(plan)})
        return type("Response", (), {"content": _simple_synthesis(user_text)})


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _simple_synthesis(text: str) -> str:
    context_match = re.search(r"Context:\n(.*)", text, flags=re.DOTALL)
    if context_match:
        context = context_match.group(1).strip()
        if context:
            return f"Synthesis based on prior steps:\n{context}"
    return "Synthesis complete."


def create_llm() -> Any:
    """
    Try common providers from environment variables.
    Falls back to a deterministic local planner/synthesizer.
    """
    try:
        import os

        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI

            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            return ChatOpenAI(model=model, temperature=0)
        if os.getenv("ANTHROPIC_API_KEY"):
            from langchain_anthropic import ChatAnthropic

            model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
            return ChatAnthropic(model=model, temperature=0)
        if os.getenv("GOOGLE_API_KEY"):
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = os.getenv("GOOGLE_MODEL", "gemini-1.5-flash")
            return ChatGoogleGenerativeAI(model=model, temperature=0)
    except Exception:
        pass
    return LocalFallbackLLM()


def build_default_mcp_connections() -> dict[str, dict[str, Any]]:
    python_executable = sys.executable
    return {
        "math": {
            "command": python_executable,
            "args": ["Tools/math_server.py"],
            "transport": "stdio",
        },
        "search": {
            "command": python_executable,
            "args": ["Tools/search_server.py"],
            "transport": "stdio",
        },
        "weather": {
            "command": python_executable,
            "args": ["Tools/weather_server.py", "--transport", "stdio"],
            "transport": "stdio",
        },
    }


async def load_mcp_tools(
    servers: list[str], connections: dict[str, dict[str, Any]] | None = None
) -> dict[str, BaseTool]:
    selected = [server.strip() for server in servers if server.strip()]
    config = connections or build_default_mcp_connections()
    missing = [server for server in selected if server not in config]
    if missing:
        raise ValueError(f"Unknown server(s): {', '.join(missing)}")

    client = MultiServerMCPClient(config)
    tools: list[BaseTool] = []
    for server in selected:
        tools.extend(await client.get_tools(server_name=server))
    return {tool.name: tool for tool in tools}


def _tool_catalog(tools: dict[str, BaseTool]) -> str:
    lines: list[str] = []
    for name, tool in sorted(tools.items()):
        arg_names = list((getattr(tool, "args", {}) or {}).keys())
        args = ", ".join(arg_names) if arg_names else "no args"
        description = (tool.description or "").splitlines()[0]
        lines.append(f"- {name}({args}): {description}")
    return "\n".join(lines) if lines else "- no tools available"


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.IGNORECASE).replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", cleaned)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []


def _normalize_plan(raw_plan: list[dict[str, Any]]) -> list[PlanStep]:
    normalized: list[PlanStep] = []
    for idx, item in enumerate(raw_plan, start=1):
        description = str(item.get("description") or f"Step {idx}")
        tool = item.get("tool")
        if isinstance(tool, str):
            tool = tool.strip() or None
        else:
            tool = None
        args = item.get("args")
        if not isinstance(args, dict):
            args = None
        normalized.append(
            {
                "step": idx,
                "description": description,
                "tool": tool,
                "args": args,
            }
        )
    return normalized


def _extract_city(goal: str) -> str:
    known_cities = [
        "london",
        "paris",
        "new york",
        "tokyo",
        "karachi",
        "lahore",
        "islamabad",
        "rawalpindi",
        "dubai",
        "berlin",
        "sydney",
        "chicago",
    ]
    lower_goal = goal.lower()
    for city in known_cities:
        if city in lower_goal:
            return city.title()
    return "Karachi"


def _arg_names_for(tool: BaseTool) -> list[str]:
    return list((getattr(tool, "args", {}) or {}).keys())


def _fallback_plan(goal: str, tools: dict[str, BaseTool]) -> list[PlanStep]:
    lower_goal = goal.lower()
    steps: list[PlanStep] = []
    step_no = 1

    calculator_tool = tools.get("calculator")
    if calculator_tool and re.search(r"\b(tables|chairs|people)\b", lower_goal):
        people_match = re.search(r"(\d+)\s+people", lower_goal)
        people = int(people_match.group(1)) if people_match else 100
        steps.append(
            {
                "step": step_no,
                "description": "Calculate required tables (8 per table) and total chairs.",
                "tool": "calculator",
                "args": {"expression": f"ceil({people}/8)"},
            }
        )
        step_no += 1
    elif calculator_tool and "calculate" in lower_goal:
        expression = _extract_expression_from_goal(goal)
        steps.append(
            {
                "step": step_no,
                "description": "Compute the requested calculation.",
                "tool": "calculator",
                "args": {"expression": expression},
            }
        )
        step_no += 1

    search_tool_name = "search_news" if "news" in lower_goal and "search_news" in tools else None
    if not search_tool_name and "search_web" in tools:
        search_tool_name = "search_web"

    if search_tool_name and re.search(r"\b(find|look up|history|price|ticket|search|average)\b", lower_goal):
        query = goal
        if "ticket" in lower_goal:
            query = "average outdoor event ticket price"
        arg_name = _arg_names_for(tools[search_tool_name])[0]
        steps.append(
            {
                "step": step_no,
                "description": "Find relevant public information from the web.",
                "tool": search_tool_name,
                "args": {arg_name: query},
            }
        )
        step_no += 1

    weather_tool_name = None
    for candidate in ("get_current_weather", "get_weather"):
        if candidate in tools:
            weather_tool_name = candidate
            break
    if weather_tool_name and "weather" in lower_goal:
        arg_name = _arg_names_for(tools[weather_tool_name])[0]
        steps.append(
            {
                "step": step_no,
                "description": "Check the weather conditions for planning.",
                "tool": weather_tool_name,
                "args": {arg_name: _extract_city(goal)},
            }
        )
        step_no += 1

    if not steps and search_tool_name:
        arg_name = _arg_names_for(tools[search_tool_name])[0]
        steps.append(
            {
                "step": step_no,
                "description": "Collect relevant information.",
                "tool": search_tool_name,
                "args": {arg_name: goal},
            }
        )
        step_no += 1

    steps.append(
        {
            "step": step_no,
            "description": "Summarize all collected results for the user goal.",
            "tool": None,
            "args": None,
        }
    )
    return steps


def _extract_expression_from_goal(goal: str) -> str:
    text = goal.lower()
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(numbers) >= 2:
        a, b = numbers[0], numbers[1]
        if "plus" in text or "add" in text:
            return f"{a} + {b}"
        if "minus" in text or "subtract" in text:
            return f"{a} - {b}"
        if "times" in text or "multipl" in text:
            return f"{a} * {b}"
        if "divide" in text or "divided" in text:
            return f"{a} / {b}"

    compact = re.sub(r"[^0-9\+\-\*\/\.\(\)\s]", " ", text)
    compact = re.sub(r"\s+", " ", compact).strip()
    if re.search(r"\d", compact):
        return compact
    return "0"


def _coerce_tool_args(tool: BaseTool, provided: dict[str, Any] | None, fallback_text: str) -> dict[str, Any]:
    expected = _arg_names_for(tool)
    if not expected:
        return {}

    raw = provided or {}
    coerced: dict[str, Any] = {}
    for name in expected:
        if name in raw:
            coerced[name] = raw[name]

    leftover_values = [value for key, value in raw.items() if key not in coerced]
    for name in expected:
        if name not in coerced and leftover_values:
            coerced[name] = leftover_values.pop(0)

    if len(expected) == 1 and expected[0] not in coerced:
        coerced[expected[0]] = fallback_text

    schema = getattr(tool, "args", {}) or {}
    for key, value in list(coerced.items()):
        value_type = str(schema.get(key, {}).get("type", "")).lower()
        if value_type == "integer" and isinstance(value, str) and value.strip().isdigit():
            coerced[key] = int(value.strip())
        elif value_type == "number" and isinstance(value, str):
            try:
                coerced[key] = float(value.strip())
            except ValueError:
                pass
    return coerced


async def _invoke_tool(tool: BaseTool, args: dict[str, Any]) -> Any:
    if hasattr(tool, "ainvoke"):
        return await tool.ainvoke(args)
    return tool.invoke(args)


def _normalize_result(value: Any) -> str:
    if isinstance(value, list):
        chunks: list[str] = []
        for item in value:
            if isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    chunks.append(str(item["text"]))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
            else:
                chunks.append(str(item))
        return "\n\n".join(chunks).strip()
    return str(value)


def make_planner_node(llm: Any, tools: dict[str, BaseTool]):
    async def planner_node(state: AgentState) -> dict[str, Any]:
        prompt = PLAN_PROMPT.format(tool_catalog=_tool_catalog(tools))
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=state["goal"]),
            ]
        )
        raw = _message_text(response)
        parsed = _extract_json_array(raw)
        plan = _normalize_plan(parsed)
        if isinstance(llm, LocalFallbackLLM):
            plan = _fallback_plan(state["goal"], tools)
        elif not plan:
            plan = _fallback_plan(state["goal"], tools)
        return {
            "plan": plan,
            "current_step": 0,
            "results": [],
        }

    return planner_node


def make_executor_node(llm: Any, tools: dict[str, BaseTool]):
    async def executor_node(state: AgentState) -> dict[str, Any]:
        current = state["current_step"]
        plan = state["plan"]
        if current >= len(plan):
            return {}

        step = plan[current]
        tool_name = step.get("tool")
        args = step.get("args")

        if tool_name and tool_name in tools:
            tool = tools[tool_name]
            safe_args = _coerce_tool_args(tool, args, step["description"])
            try:
                raw_result = await _invoke_tool(tool, safe_args)
                result = _normalize_result(raw_result)
            except Exception as exc:  # noqa: BLE001
                result = f"Tool '{tool_name}' failed: {exc}"
        else:
            context = "\n".join(
                f"Step {item['step']} ({item['description']}): {item['result']}"
                for item in state["results"]
            )
            response = llm.invoke(
                [
                    HumanMessage(
                        content=(
                            f"Goal: {state['goal']}\n"
                            f"Current step: {step['description']}\n\n"
                            f"Context:\n{context}"
                        )
                    )
                ]
            )
            result = _message_text(response)

        updated_results = state["results"] + [
            {
                "step": step["step"],
                "description": step["description"],
                "tool": tool_name,
                "args": args,
                "result": str(result),
            }
        ]
        return {
            "current_step": current + 1,
            "results": updated_results,
        }

    return executor_node


def _route_after_execute(state: AgentState) -> str:
    return "executor_node" if state["current_step"] < len(state["plan"]) else "end"


def build_planner_executor_graph(llm: Any, tools: dict[str, BaseTool]):
    graph = StateGraph(AgentState)
    graph.add_node("planner_node", make_planner_node(llm, tools))
    graph.add_node("executor_node", make_executor_node(llm, tools))

    graph.add_edge(START, "planner_node")
    graph.add_edge("planner_node", "executor_node")
    graph.add_conditional_edges(
        "executor_node",
        _route_after_execute,
        {"executor_node": "executor_node", "end": END},
    )
    return graph.compile()


async def run_goal(goal: str, servers: list[str] | None = None) -> AgentState:
    selected_servers = servers or ["math", "search", "weather"]
    llm = create_llm()
    tools = await load_mcp_tools(selected_servers)
    app = build_planner_executor_graph(llm, tools)
    final_state = await app.ainvoke(
        {
            "goal": goal,
            "plan": [],
            "current_step": 0,
            "results": [],
        }
    )
    return final_state


def run_goal_sync(goal: str, servers: list[str] | None = None) -> AgentState:
    return asyncio.run(run_goal(goal, servers=servers))
