# 04 — Tool-calling ReAct agent

## What it teaches

How to give an LLM access to Python functions (tools) and let it
decide when to call them. Uses LangGraph's `create_react_agent`
prebuilt, which gives you the canonical **ReAct** (Reason + Act) loop
without writing the graph by hand.

## The graph

`create_react_agent` builds this for you:

```
START → agent ─tool_calls?─► tools ──► agent ──► …  ─done─► END
```

The agent node calls the LLM. If the response contains tool calls,
control jumps to the `tools` node, which executes them, then loops
back to `agent`. When the LLM replies with no tool calls, the loop
exits.

## How it works

1. **Tools are plain Python functions** wrapped with the `@tool`
   decorator. Their docstring + type hints become the schema the LLM
   sees. (`react_agent.py:25`, `react_agent.py:36`)
2. We pull a tool-capable model with `get_tool_model()` (defaults to
   `llama3.1:latest` — set `OLLAMA_TOOL_MODEL` to change).
3. `create_react_agent(llm, tools=[...])` returns a compiled graph
   ready to invoke. (`react_agent.py:43`)
4. After invoking, we walk every message in the returned state so the
   tool calls are visible — that's the educational part. In a real
   app you'd usually just print the final assistant message.

## Tools

| Name | Signature | What it does |
|---|---|---|
| `calculator` | `(expression: str) -> str` | Evaluates a sanitized arithmetic expression. |
| `current_time` | `() -> str` | Returns local ISO timestamp. |

## LangGraph concepts introduced

- The `@tool` decorator (turns a function into a tool schema)
- The `create_react_agent` prebuilt
- The ReAct loop (LLM → tools → LLM → …)
- Inspecting `tool_calls` on assistant messages

## Required Ollama models

```bash
ollama pull llama3.1
```

Gemma will *not* work here — it doesn't emit OpenAI-style tool calls.
Other good choices: `qwen2.5`, `mistral-nemo`.

## Run it

```bash
.venv/bin/python 04_tool_calling_react/react_agent.py
```

## Try this

- `what's 17 * 23?`                → calls `calculator("17 * 23")` → answers `391`
- `what time is it right now?`     → calls `current_time()`
- `if it's now and I sleep 8 hours, what time do I wake up?` → may chain both tools
- `what's the capital of France?`  → no tool call, plain answer

## What to read next

→ [`05_memory_checkpointer`](../05_memory_checkpointer/README.md) — make the agent remember across turns.
