# 02 — Streaming chatbot

## What it teaches

How to stream LLM tokens to the terminal as soon as they're produced,
using `graph.stream(..., stream_mode="messages")`.

## The graph

```
START → chatbot → END
```

(Same graph as example 01 — the only difference is how we *consume* it.)

## How it works

1. The graph is built exactly as in example 01.
2. Instead of `graph.invoke(...)`, we call `graph.stream(..., stream_mode="messages")`.
   That mode yields a `(chunk, metadata)` tuple for **every token** any
   LLM node in the graph emits. (`chatbot.py:48`)
3. We print each chunk's `content` with `flush=True`, so the terminal
   shows tokens as they arrive — same effect as the ChatGPT UI.

## Other stream modes worth knowing

- `stream_mode="values"` — yields the **full state** after each node finishes.
- `stream_mode="updates"` — yields just the state **diff** each node produces.
- `stream_mode="messages"` — yields **token-level** chunks from LLM calls (what we use here).
- `stream_mode="debug"` — verbose events for tracing.

## LangGraph concepts introduced

- `graph.stream(...)` and `stream_mode`
- The difference between graph-step events and token-level events

## Required Ollama models

```bash
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 02_streaming_chatbot/chatbot.py
```

## Try this

- `Write a short story about a curious robot.` — you should see words appear gradually.
- `Count from 1 to 20 slowly.` — tokens stream one by one.

## What to read next

→ [`03_conditional_routing`](../03_conditional_routing/README.md) — branch to different nodes based on the input.
