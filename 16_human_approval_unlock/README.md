# 16 — Human approval before unlocking the door

## What it teaches

A pattern for **physical-world consequence + HITL**: gather independent
pieces of evidence deterministically, present them to the human, and
let them make the final call. The LLM is intentionally *not* trusted
to decide alone whether to unlock the door.

## The graph

```
START → check_calendar → check_camera → check_residents → approve_and_unlock → END
                                                                  │
                                                       interrupt() ↑↓ Command(resume=...)
```

## How it works

1. Three deterministic check nodes inspect: the calendar (is the
   cleaner scheduled right now?), the front-door camera (is there a
   person?), and known-phone presence (is a resident home?).
2. `approve_and_unlock` calls `interrupt(...)` with all three flags.
3. The main loop shows the evidence as `✓`/`✗` and asks y/N.
4. Only on `y` does `lock.unlock` get called.

## LangGraph concepts re-used

- Multiple deterministic checks feeding into one HITL approval
- `interrupt()` payload carries structured evidence, not just text
- Checkpointer required for resume

## Required Ollama models

None — this example doesn't call any LLM. All logic is deterministic.

(In a real deployment you might add an LLM node up front to
*classify* the natural-language request into an intent before
running the checks.)

## Run it

```bash
.venv/bin/python 16_human_approval_unlock/unlock.py
```

## Try this

- `Unlock the front door for the cleaner` — see the evidence list,
  approve or deny.
- Edit `applied_stubs.calendar_today()` to remove the cleaner event
  and rerun — `in_scheduled_window` should now be `✗`.

## What to read next

→ [`17_internet_troubleshooting`](../17_internet_troubleshooting/README.md) — multi-step diagnosis.
