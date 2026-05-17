# 14 — Home Assistant + Node-RED supervisor

## What it teaches

A practical **supervisor pattern** plus **HITL** on top of two
different home-automation backends. The supervisor picks whether the
request is best handled by a direct Home Assistant service call or by
triggering an existing Node-RED flow. Either way, the action is shown
to the human and only executed on approval.

## The graph

```
START → supervisor ─┬─► hass_agent    ─┐
                    └─► nodered_agent ─┴─► approval (interrupt) → END
```

## How it works

1. **`supervisor`** uses `with_structured_output(Route)` to pick
   `hass` or `nodered` based on whether the user named a scene/routine.
2. **`hass_agent`** drafts a single service-call line, given the live
   home state (from `applied_stubs.home_state()`).
3. **`nodered_agent`** maps the request to one of a small set of
   existing flow names (movie_mode, bedtime, …).
4. **`approval`** calls `interrupt(...)` showing the proposed action.
   The main loop prompts the user; on `y` it calls
   `hass_call_service` (the stub) to "execute".

## Things to notice

- The `supervisor` and `approval` nodes share a single
  `MemorySaver` checkpointer so the interrupt can resume cleanly.
- Tools never fire until the human approves — this is the right
  shape for any irreversible action.

## LangGraph concepts re-used

- Supervisor pattern (from example 08)
- `interrupt()` + `Command(resume=...)` (from example 07)
- Structured output for routing decisions

## Required Ollama models

```bash
ollama pull llama3.2:3b   # for the supervisor's structured output
ollama pull gemma4        # for the worker prose
```

## Run it

```bash
.venv/bin/python 14_home_assistant_supervisor/ha_supervisor.py
```

## Try this

- `turn on the kitchen light at 200 brightness` → routes to **hass_agent**, then asks for approval
- `start movie mode` → routes to **nodered_agent** (flow=`movie_mode`)
- Decline an approval (`n`) and confirm `[executed]` lines do *not* appear.

## What to read next

→ [`15_safety_aware_automation`](../15_safety_aware_automation/README.md) — conditional gating before bulk actions.
