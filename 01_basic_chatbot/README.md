# 01 — Basic chatbot

## What it teaches

The smallest possible LangGraph: one node, one edge, a typed state
dict, and the `add_messages` reducer that auto-appends new messages
instead of overwriting them.

## The graph

```
START → chatbot → END
```

## How it works

1. `State` is a `TypedDict` with one field, `messages`, annotated with
   the `add_messages` reducer. When a node returns a new message
   (or list of messages), the reducer appends it to the existing list
   instead of replacing it. (`chatbot.py:18`)
2. `chatbot(state)` takes the full message history, calls the LLM,
   and returns the model's reply wrapped in `{"messages": [...]}`.
   The reducer takes care of merging. (`chatbot.py:25`)
3. `StateGraph(State)` is wired with one node and two edges
   (`START → chatbot → END`), then `.compile()` produces a runnable
   `graph` object. (`chatbot.py:30`)
4. The bottom of the file is an interactive REPL: read input, invoke
   the graph with one `HumanMessage`, print the last message in the
   returned state.

## LangGraph concepts introduced

- `StateGraph` and the `START` / `END` sentinels
- Typed state via `TypedDict`
- The `add_messages` reducer
- `.invoke()` on a compiled graph

## Required Ollama models

```bash
ollama pull gemma4
```

(or whatever you set as `OLLAMA_CHAT_MODEL`)

## Run it

From the crash-course root:

```bash
.venv/bin/python 01_basic_chatbot/chatbot.py
```

Type `q` to exit.

## Try this

- `Hello, who are you?`
- `Write a haiku about graphs.`
- `What's 12 + 30?`

Notice that the bot has **no memory** between turns — every call
starts a fresh `State` with just your latest message. We fix that
in example 05.

## What to read next

→ [`02_streaming_chatbot`](../02_streaming_chatbot/README.md) — stream tokens as they're generated.
