# 22 — Email triage with approval

## What it teaches

The canonical **classify → draft → approve → send** pipeline,
iterated over an inbox queue. Each email goes through:

1. Structured classification (urgency + needs_reply)
2. Draft a reply (skipped if `needs_reply=False`)
3. HITL approve / decline
4. Loop back if more in queue

## The graph

```
START → load → take_next → classify → draft → approve ─┬─► (more)─► take_next
                                                       └─► END
```

## How it works

- `queue` holds remaining emails; `take_next` pops one into `current`.
- `classify` uses structured output to label urgency.
- `draft` writes a reply (or "skip" string if no reply needed).
- `approve` interrupts with the draft for human review.
- A conditional edge loops back if any items remain.

## LangGraph concepts re-used

- Queue-driven loops (state field carries remaining items)
- Structured output (urgency classification)
- `interrupt()` per item, with the loop re-entering after each resume

## Required Ollama models

```bash
ollama pull llama3.2:3b
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 22_email_triage/triage.py
```

Press `y/N` for each draft, or `q` to abort the rest.

## What to read next

→ [`23_customer_support`](../23_customer_support/README.md) — RAG + escalation routing.
