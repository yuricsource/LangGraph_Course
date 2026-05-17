# 29 — Four-agent workflow

## What it teaches

Extension of the supervisor pattern (example 08) to **four specialist
roles**: planner, researcher, executor, critic. The supervisor still
makes routing decisions, but the workflow has a natural ordering
(plan → research → execute → critique → finish).

## The graph

```
START → supervisor ─┬─► planner    ─┐
                    ├─► researcher ─┤
                    ├─► executor   ─┤  (all loop back to supervisor)
                    ├─► critic     ─┤
                    └─► END (supervisor returns FINISH)
                    ▲                │
                    └────────────────┘
```

## How it works

- Each worker has its own system prompt and produces a single message.
- The supervisor inspects the conversation and either picks the next
  worker or emits `FINISH` (once the critic approves OR the turn cap is hit).
- A bool `approved` is set when the critic's reply starts with "APPROVE".

## LangGraph concepts re-used

- Supervisor pattern (example 08)
- Multiple workers sharing one `messages` channel
- Hard turn cap as a backstop (also example 08)
- Two-level decision: supervisor LLM + deterministic `approved` flag

## Required Ollama models

```bash
ollama pull llama3.2:3b
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 29_multi_agent_workflow/multi_agent.py
```

## Try this

- `Explain how solar panels work in simple terms.`
- `Plan a healthy lunch for someone training for a 10k.`

You should see roughly: `supervisor → planner → supervisor → researcher → supervisor → executor → supervisor → critic → supervisor → FINISH`.

## What to read next

→ [`30_long_running_durable`](../30_long_running_durable/README.md) — pause/resume across sessions.
