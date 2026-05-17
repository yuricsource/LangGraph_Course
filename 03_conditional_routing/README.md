# 03 — Conditional routing

## What it teaches

How to branch in a `StateGraph`: a classifier node decides which path
the request should take, then `add_conditional_edges` dispatches to one
of several specialist nodes.

## The graph

```
                    ┌──→ math      ──┐
START → router ─────┼──→ translate ──┼──→ END
                    └──→ chat      ──┘
```

## How it works

1. `State` now has two fields: `messages` (with `add_messages`) and a
   plain string `route`. (`routing.py:21`)
2. `router(state)` shows the user's last message to the LLM with a
   strict classification prompt and writes the result into `state["route"]`.
   (`routing.py:34`)
3. `pick_next(state)` is the **selector**: a plain function returning
   the name of the next node. It can return any of the string keys
   declared in the mapping passed to `add_conditional_edges`.
   (`routing.py:62`)
4. `add_conditional_edges("router", pick_next, {...})` wires the
   branch: after `router` runs, LangGraph calls `pick_next`, looks up
   the result in the mapping, and dispatches to that node. (`routing.py:73`)
5. Each specialist node (`math_node`, `translate_node`, `chat_node`)
   prepends its own `SystemMessage` and answers, then runs straight
   to `END`.

## LangGraph concepts introduced

- Multi-field state (`messages` + custom fields)
- `add_conditional_edges(node, selector, {key: target})`
- Selector functions whose return type uses `Literal[...]` for safety
- Specialist nodes sharing a state schema

## Required Ollama models

```bash
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 03_conditional_routing/routing.py
```

## Try this

- `what's 17 * 23?`         → routes to **math**
- `translate "good morning" to japanese` → routes to **translate**
- `tell me a fun fact about octopuses` → routes to **chat**

The `[routed to: …]` line before each reply shows which branch was taken.

## What to read next

→ [`04_tool_calling_react`](../04_tool_calling_react/README.md) — let the LLM call Python functions.
