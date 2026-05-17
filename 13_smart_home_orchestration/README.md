# 13 — Smart home orchestration

## What it teaches

A practical **ReAct agent** wired to a (stubbed) smart-home backend.
Given "the house feels hot", it inspects state, weather, and prices,
then issues `cover.close` / `climate.set_temperature` calls — or
decides to wait.

## The graph

`create_react_agent` builds the canonical ReAct loop:

```
START → agent ─tool_calls?─► tools ──► agent ──► … ─done─► END
```

## Tools

| Tool | What it does |
|---|---|
| `get_home_state` | Snapshot of temps, occupancy, blinds, AC, solar, battery |
| `get_weather_forecast` | Next 6 hours of forecast |
| `get_energy_prices` | Next 12 hours of tariff |
| `close_blinds(zone)` | Closes blinds in a zone (calls `cover.close`) |
| `run_ac(zone, target_c)` | Turns on AC (calls `climate.set_temperature`) |
| `wait_and_recheck(reason)` | No-op with a reason string |

All "service calls" go through `hass_call_service` in
[`applied_stubs.py`](../applied_stubs.py), which records what was
"called" but performs no real action. Swap this module for a thin
adapter over Home Assistant's REST API to deploy.

## How decisions get made

The LLM judges: is indoor temp already high? Is solar > 4 kW (free
power = AC is cheap)? Are prices about to drop? Is anyone home?
Then it picks the cheapest sufficient action.

## LangGraph concepts re-used

- `@tool` decorator (from example 04)
- `create_react_agent` prebuilt
- Tools that **mutate external state** (the side-effect of `close_blinds`)

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 13_smart_home_orchestration/orchestrate.py
```

## Try this

- `The house feels hot` — agent should check state and pick an action
- `It's getting warm but power is expensive right now` — should favor closing blinds over AC
- `Will it cool down soon?` — should fetch the forecast

After each turn the script prints `[actions taken]` showing the
`hass_call_service` calls — your verification that real services
would have been triggered.

## What to read next

→ [`14_home_assistant_supervisor`](../14_home_assistant_supervisor/README.md) — supervisor over multiple home subsystems.
