# 08 — Multi-agent supervisor

## What it teaches

The **supervisor** multi-agent pattern: one LLM (the supervisor)
inspects the conversation and decides which specialist agent should
run next. Each specialist has its own system prompt and writes back
into the shared `messages`. The supervisor stops the loop by emitting
`FINISH`.

## The graph

```
START → supervisor ─┬──► researcher ──┐
                    │                  │
                    ├──► writer    ────┤  (workers loop back to supervisor)
                    │                  │
                    └──► END (when supervisor returns FINISH)
                    ▲                  │
                    └──────────────────┘
```

## How it works

1. **Shared state**: `messages` (with the `add_messages` reducer) plus
   a string `next` telling LangGraph which node to run after the
   supervisor. (`supervisor.py:28`)
2. **Supervisor uses structured output** to guarantee its decision is
   parseable. The `Route` Pydantic model uses
   `Literal["researcher", "writer", "FINISH"]`, so the supervisor
   cannot return anything else. (`supervisor.py:36`, `supervisor.py:58`)
3. **Workers** are vanilla LLM nodes:
   - `researcher` → gathers bulleted facts
   - `writer`     → turns facts into a polished prose answer

   Each worker reads the shared `messages` (so it can see what other
   workers produced) and appends its own reply.
4. **The loop**: each worker edge points back to `supervisor`, not to
   `END`. The supervisor is the only node that can route to `END` via
   the `pick_next` selector mapping `FINISH` → `END`. (`supervisor.py:90`)
5. `recursion_limit=12` is set on the invocation to prevent infinite
   ping-pong if the supervisor never says `FINISH`.
6. **Turn cap (`MAX_TURNS=3`)** is a hard safety net for small models.
   Small LLMs reliably emit `FINISH` only some of the time — they often
   loop on `writer → writer → writer`. The `supervisor` node tracks how
   many times it has run and forces `FINISH` once it reaches the cap.
   In production this is the standard pattern: trust the LLM's
   judgement, but cap iterations as a backstop. (`supervisor.py:64`)

## LangGraph concepts introduced

- The supervisor multi-agent pattern
- Combining `with_structured_output` + `add_conditional_edges` for
  type-safe routing
- Loops in the graph (worker → supervisor → worker)
- `config={"recursion_limit": N}` as a runtime safety net
- An in-state turn counter as a deterministic backstop when the LLM
  forgets to emit the FINISH sentinel

## Required Ollama models

```bash
ollama pull llama3.1     # supervisor needs structured output / tool support
ollama pull gemma4       # fine for the workers (default OLLAMA_CHAT_MODEL)
```

The supervisor uses `OLLAMA_TOOL_MODEL`; workers use `OLLAMA_CHAT_MODEL`.

## Run it

```bash
.venv/bin/python 08_multi_agent_supervisor/supervisor.py
```

## Try this

- `Explain why the sky is blue in one paragraph.`
- `What were the top three causes of WWI?`

Watch the trace — you should see something like:

```
[supervisor → researcher]
[researcher] - fact 1\n- fact 2 ...
[supervisor → writer]
[writer]    A polished paragraph using those facts.
[supervisor → FINISH]
```

## What to read next

→ [`09_plan_and_execute`](../09_plan_and_execute/README.md) — a planner writes steps, an executor runs them.
