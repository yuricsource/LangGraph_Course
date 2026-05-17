# 15 — Safety-aware automation

## What it teaches

How to compose **deterministic safety gates** as a chain of small,
single-purpose nodes — no LLM involvement. Each gate inspects state
and may add an entry to the `blocked` list with a reason. The final
executor only acts on items still in `safe`.

This is a critical pattern for "bulk action" voice commands: LLMs
should NOT be trusted to decide whether to leave the oven powered;
the gate code makes that decision deterministically.

## The graph

```
START → init → block_cooking → block_garage → block_pets → block_lock
                                                        ↓
                                                     reconcile → execute → END
```

## How it works

1. **`init`** seeds `safe` with all candidate devices.
2. **`block_*` nodes** are pure Python — they read `home_state()` and
   each appends `(device, reason)` to `blocked` if its condition trips.
   No LLM calls. (`safety.py:36-58`)
3. **`reconcile`** removes blocked devices from `safe`.
4. **`execute`** issues `turn_off` for everything that survived.

## Why no LLM in the gates?

Safety-critical decisions should be **auditable and testable**.
Inserting an LLM means a stochastic component in the safety chain —
unacceptable for "did the agent leave the oven on" questions. Use the
LLM for the *creative* parts of the pipeline (deciding what the user
wants), then hand off to deterministic gates for the dangerous parts.

## LangGraph concepts re-used

- Linear `StateGraph` (no LLM nodes needed)
- Cumulative state via simple list-append updates
- Pattern: LLM up front for intent, deterministic gates for safety

## Required Ollama models

None. This example doesn't call any LLM.

## Run it

```bash
.venv/bin/python 15_safety_aware_automation/safety.py
```

## Try this

Type any message — the agent ignores the words and runs its safety
pass over the (fake) home state. Edit `applied_stubs.home_state()`
to flip e.g. `"oven": "on"` and rerun to see different things get blocked.

## What to read next

→ [`16_human_approval_unlock`](../16_human_approval_unlock/README.md) — multi-factor checks + human approval.
