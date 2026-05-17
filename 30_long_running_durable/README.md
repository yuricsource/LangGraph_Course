# 30 — Long-running durable workflow

## What it teaches

**Durable execution**: a multi-step onboarding flow that pauses
between each question, persists state to **SQLite**, and can be
resumed *across process restarts* by passing the same `thread_id`.

Use this shape for any workflow that may pause for minutes, hours, or
days — travel planning, procurement, audits, multi-day onboarding.

## The graph

```
START → collect_name → collect_email → collect_preferences → confirm ──┐
                                                              │         │
                                                              ▼         │
                                                       (yes)→ END       │
                                                       (no) →───────────┘
                                                       restart with same thread_id
```

Each "collect" node calls `interrupt()` to ask one question and then
exits. The next `invoke` resumes from where the interrupt fired.

## Why SQLite vs MemorySaver?

`MemorySaver` only survives in-process. Once `python script.py`
exits, the state is gone. `SqliteSaver` writes to a file
(`onboarding.sqlite`), so even if the process is killed mid-flow,
you can `python durable.py` again, paste the `thread_id`, and pick up
exactly where you stopped.

For multi-instance production: swap to `PostgresSaver`.

## LangGraph concepts re-used

- `SqliteSaver.from_conn_string(...)` as a checkpointer
- `interrupt()` per node — each question is a separate pause
- `graph.get_state(cfg).next` to inspect where a paused thread will resume
- `Command(resume=...)` to feed answers back

## Required Ollama models

None — this example is pure orchestration with no LLM calls. The
point is the *durability*, not the AI.

## Run it

```bash
.venv/bin/python 30_long_running_durable/durable.py
```

## Try this

1. Run the script. Press Enter for a new thread. **Note the
   `thread_id`** that prints.
2. Answer the first question, then Ctrl-C.
3. Re-run the script. Paste the `thread_id` when prompted. The graph
   resumes at the next question — your earlier answer is still there.

This is the same primitive used by LangGraph's production cloud
runtime; it just persists to a managed Postgres instead of SQLite.

## What to read next

You've finished the crash course. The top-level
[`README.md`](../README.md) lists all 30 examples — remix them.
