# 18 — Energy-aware scheduling

## What it teaches

How to use **structured output** to make an LLM produce a strict,
typed schedule — one decision per appliance with a start_hour and a
reason — instead of free-form text. The output is a Pydantic
`Schedule(decisions=[Decision, ...])` that downstream code can
consume directly.

## The graph

```
START → gather → decide → END
```

## How it works

1. `gather` builds a context block with solar, battery, prices, and
   forecast cloud cover (all from `applied_stubs`).
2. `decide` calls `llm.with_structured_output(Schedule)`. The LLM
   must emit a JSON list of `Decision` objects matching the schema —
   one per appliance.
3. The REPL just prints each decision.

## LangGraph concepts re-used

- `with_structured_output` with a nested schema (`Schedule(list[Decision])`)
- Pure "thinking" graph — no tool calls, no side effects

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 18_energy_optimization/energy.py
```

Press Enter to plan; the agent re-reads `applied_stubs` for each invocation.

## Try this

Edit `applied_stubs.energy_prices()` to shift the price trough, or
`weather_forecast()` to add more clouds, then rerun — the schedule
should track the change.

## What to read next

→ [`19_morning_routine`](../19_morning_routine/README.md) — branching on day type.
