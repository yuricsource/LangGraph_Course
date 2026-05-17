# 25 — IoT anomaly → ticket workflow

## What it teaches

Combine **deterministic threshold logic** with **LLM trend
classification** in one short pipeline. Threshold breach is a hard
fact (computed in Python); the LLM only judges whether the *trend*
is normal/warning/critical.

## The graph

```
START → read → diagnose (LLM, structured) → maybe_ticket → END
```

## How it works

1. `read` fetches readings + thresholds from the stub.
2. `diagnose` includes both the readings and the deterministic "over
   max" count in its context, then asks the LLM for a structured
   `(status, note)` pair.
3. `maybe_ticket` opens a maintenance ticket if `status == 'critical'`.

## LangGraph concepts re-used

- Pure-Python preprocessing feeding into a structured-output LLM
- Branching on a status field via plain `if` (not `add_conditional_edges`)

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 25_iot_monitoring/iot.py
```

## Try this

- `press_03` — the stub returns readings spiking past the max
  threshold; the LLM should classify as `critical` and a ticket gets opened.
- `temp_01` (or any other id) — normal readings; no ticket.

## What to read next

→ [`26_research_assistant`](../26_research_assistant/README.md) — multi-step research with citations.
