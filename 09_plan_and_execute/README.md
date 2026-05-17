# 09 — Plan and execute

## What it teaches

The classic **plan-and-execute** agent pattern: instead of letting the
LLM react one step at a time (ReAct), we ask it to write a multi-step
plan up front, execute the steps one at a time, and re-plan after
each step. This often produces more coherent results on multi-step
tasks than a pure ReAct loop.

## The graph

```
START → planner → executor → replanner ──┐
                    ▲                      │
                    └──────────────────────┘  (loop until plan is empty)
                                       │
                                       └──► END (replanner sets `answer`)
```

## How it works

1. **`planner`** — uses `llm.with_structured_output(Plan)` to produce
   a list of concrete steps. (`plan_execute.py:43`)
2. **`executor`** — pops the first step, asks the LLM to do exactly
   that step (with the task + work-so-far as context), and records
   `(step, result)` in `state["past_steps"]`. (`plan_execute.py:57`)
3. **`replanner`** — looks at the remaining work and either:
   - sets `state["answer"]` and clears the plan (we're done), or
   - rewrites `state["plan"]` with the remaining steps
   (`plan_execute.py:72`)
4. **`done_or_continue`** — a tiny selector that ends the graph when
   the plan is empty. (`plan_execute.py:88`)

## Why split `executor` from `replanner`?

The executor focuses on one small task at a time. The replanner takes
a step back and reconsiders the whole plan — this is what gives the
agent the ability to drop now-unnecessary steps, insert new ones,
or notice that it's already finished.

## LangGraph concepts introduced

- A custom state schema with tuple-list history (`past_steps`)
- Two **different** structured-output schemas (`Plan` and `Replan`)
  used by two **different** nodes
- A node that conditionally writes to `state["answer"]` to signal "done"

## Required Ollama models

```bash
ollama pull llama3.1
```

The planner and replanner use structured output, so use a tool-capable
model (`OLLAMA_TOOL_MODEL`).

## Run it

```bash
.venv/bin/python 09_plan_and_execute/plan_execute.py
```

## Try this

- `Plan a 3-day trip to Lisbon for a foodie.`
- `Write a short bedtime story about a fox and a moon, with three scenes.`
- `Explain how HTTPS works to a teenager, building up step by step.`

You'll see the plan, then `[did] step → result` lines as each step
runs, possibly a `[replan]` updating the remaining work, and finally
the `[answer]`.

## What to read next

→ [`10_rag_agent`](../10_rag_agent/README.md) — ground answers in a tiny document collection.
