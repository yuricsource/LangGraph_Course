# 21 — Personal assistant with memory

## What it teaches

Combine the **ReAct prebuilt + a checkpointer** to get a stateful
agent that remembers tools' outputs and your preferences across
turns of the same thread.

## The graph

`create_react_agent` builds the standard ReAct loop, plus the
checkpointer keeps state per `thread_id`.

## Tools

- `show_calendar()` — today's events
- `show_inbox()`    — current unread emails

## Pattern: memory + tools

`create_react_agent(..., checkpointer=MemorySaver())` adds persistence
to the prebuilt agent. Pass the same `thread_id` each turn and the
agent sees the full conversation, including past tool results.

## LangGraph concepts re-used

- ReAct prebuilt (example 04)
- `MemorySaver` + `thread_id` (example 05)

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 21_personal_assistant_memory/assistant.py
```

## Try this (in one session)

1. `My name is Sam and I hate early morning meetings.`
2. `What's on my calendar today?`     → calls `show_calendar`
3. `Any of those clash with my preferences?`  → should recall preference
4. `What's the most urgent email?`     → calls `show_inbox`

The assistant should weave together preferences and tool outputs.

## What to read next

→ [`22_email_triage`](../22_email_triage/README.md) — classify + draft + approve.
