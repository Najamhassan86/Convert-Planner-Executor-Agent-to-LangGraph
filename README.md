# Planner-Executor Converted to LangGraph

This repository now contains a full LangGraph implementation of the planner-executor workflow requested in `Quiz-Activity.pdf`.

## What Was Implemented

1. `AgentState` with:
- `goal`
- `plan`
- `current_step`
- `results`

2. Planner node:
- Takes user goal
- Calls an LLM
- Produces structured JSON plan
- Stores plan in state

3. Executor node:
- Executes exactly one step per loop iteration
- Calls MCP tools when a step includes a tool
- Uses the LLM for synthesis steps (no tool)
- Stores output and advances `current_step`

4. Graph flow:
- `START -> planner_node -> executor_node -> (loop) -> END`
- Loop terminates when all planned steps are executed

5. Tool handling:
- Uses real MCP tool names and arg schemas
- Coerces mismatched argument names/values safely
- Handles missing tool steps by falling back to synthesis

## Files

- `main.py`: CLI entrypoint for running the graph
- `graph.py`: state, nodes, graph construction, MCP loading
- `Tools/math_server.py`: existing local MCP math tools
- `Tools/search_server.py`: existing local MCP search tools
- `Tools/weather_server.py`: updated to support `stdio` and `streamable-http`

## Setup

Install dependencies:

```bash
python -m pip install langgraph langchain-mcp-adapters mcp tavily-python
```

Optional LLM provider dependencies (pick one):

```bash
python -m pip install langchain-openai
# or
python -m pip install langchain-anthropic
# or
python -m pip install langchain-google-genai
```

Set one API key if using an external model:

```bash
set OPENAI_API_KEY=your_key_here
# optional model override
set OPENAI_MODEL=gpt-4o-mini
```

If no provider key is set, the project uses a deterministic local fallback LLM so the graph still runs.

## Run

Default test case from the PDF:

```bash
python main.py
```

Custom goal:

```bash
python main.py --goal "Fetch Q3 sales data and summarize it."
```

Raw final state JSON:

```bash
python main.py --json
```

Use selected servers only:

```bash
python main.py --servers "math,search"
```

## How to Test

1. Run:
```bash
python main.py --goal "Plan an outdoor event for 150 people: calculate tables/chairs, find average ticket price, check weather, and summarize."
```
2. Verify:
- A non-empty `plan` is generated first
- Results are produced one step at a time
- `current_step` reaches `len(plan)` at completion
- At least one tool step and one synthesis step are present
3. Run with JSON output:
```bash
python main.py --json
```
4. Confirm the output state contains:
- `goal`
- `plan`
- `current_step`
- `results`

## Notes

- The graph implementation is in `graph.py` and follows the required sequential planner-executor loop.
- Tool outputs depend on network/API availability (for web search/weather).
