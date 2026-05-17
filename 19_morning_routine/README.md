# 19 — Morning routine

## What it teaches

**Branch on day type** without involving an LLM. A pure-Python
classifier maps today's date to `weekday` / `weekend` / `holiday`,
then `add_conditional_edges` dispatches to the matching routine.

This is a great place to *not* use an LLM: the classification is
trivial, the actions are scripted, and the LLM would just add latency
and uncertainty.

## The graph

```
                  ┌──► weekday_routine ──┐
START → classify ─┼──► weekend_routine ──┼──► END
                  └──► holiday_routine ──┘
```

## Each routine

- **weekday**: bright bedroom light, raise blinds, start coffee.
  Summary: forecast, first meeting, traffic.
- **weekend**: dim light, play chill playlist. No alarms.
- **holiday**: warm scene; no calendar reminders.

## LangGraph concepts re-used

- Conditional edges with no LLM in the selector
- Specialized terminal nodes per branch
- Same state shape across branches

## Required Ollama models

None.

## Run it

```bash
.venv/bin/python 19_morning_routine/routine.py
```

## Try this

The output depends on today's `date.today()`. Edit
`HOLIDAYS_2026` to add today's date and rerun to see the holiday
branch, or temporarily change `classify_day` to force a branch.

## What to read next

→ [`20_security_incident`](../20_security_incident/README.md) — classify motion events and escalate.
