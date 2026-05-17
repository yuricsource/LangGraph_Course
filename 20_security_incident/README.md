# 20 — Security incident classification

## What it teaches

The pattern **gather → classify (structured output) → branch → graded
response**. The LLM's only job is the classification — the responses
themselves are deterministic, so we don't get LLM-driven behavior in
the actuator path.

## The graph

```
                                     ┌─► low_response    ─┐
START → gather → classify (LLM) ─────┼─► medium_response ─┼─► END
                                     └─► high_response   ─┘
```

## How it works

1. `gather` collects deterministic evidence: a fake motion event,
   the zone's camera snapshot, known-phones-home, and the hour.
2. `classify` calls an LLM with `with_structured_output(Classification)`
   to produce a typed `(severity, notes)` pair.
3. `pick_response` maps severity → branch.
4. Each response node does the right thing: nothing, turn on lights,
   or full alert (lights + siren + email).

## LangGraph concepts re-used

- Structured output classification feeding `add_conditional_edges`
- Graded response based on a single `Literal` field

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 20_security_incident/incident.py
```

## Try this

- `driveway` — `applied_stubs.camera_snapshot` returns a person/vehicle
  with confidence 0.92 — likely `suspicious` or `verified_intrusion`.
- `back_yard` — no person on camera; usually `false_alarm`.

## What to read next

→ [`21_personal_assistant_memory`](../21_personal_assistant_memory/README.md) — memory across sessions.
