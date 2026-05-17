# 05 — Memory via MemorySaver

## What it teaches

How to make a graph **stateful across invocations**. By attaching a
checkpointer at compile time and passing a `thread_id` on every call,
the graph automatically reloads its previous state, runs your new
input on top of it, and saves the result.

## The graph

```
START → chatbot → END   (same as example 01, plus a checkpointer)
```

## How it works

1. We import `MemorySaver` and instantiate it. `MemorySaver` keeps
   checkpoints in an in-memory dict — fine for demos, gone when the
   process exits. (`memory.py:42`)
2. `graph = builder.compile(checkpointer=checkpointer)` attaches it.
   (`memory.py:43`)
3. Each call passes `config={"configurable": {"thread_id": ...}}`.
   Same `thread_id` = same conversation. (`memory.py:51`)
4. Before each invocation, LangGraph loads the latest checkpoint for
   that `thread_id`. The `add_messages` reducer then appends your new
   `HumanMessage` to the existing list, so the LLM sees the full
   history.

## In-process vs. durable

| Saver | Survives restart? | Use when |
|---|---|---|
| `MemorySaver` | No (in-memory dict) | demos, tests, single-process |
| `SqliteSaver` | Yes (one file) | small local apps |
| `PostgresSaver` | Yes (a real DB) | production multi-instance |

Swap by replacing `MemorySaver()` with the import + constructor from
`langgraph-checkpoint-sqlite` or `langgraph-checkpoint-postgres`.

## LangGraph concepts introduced

- Checkpointers
- `MemorySaver`
- `thread_id` in the `configurable` block
- The automatic save/load that happens around every `invoke`

## Required Ollama models

```bash
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 05_memory_checkpointer/memory.py
```

## Try this

In one session (don't quit between turns):

1. `My name is Sam and I love octopuses.`
2. `What did I just tell you about?`           → it should recall both name & topic
3. `Give me three octopus facts.`
4. `Remind me — what's my name?`               → still remembers

Now type `q`, restart the script — it gets a **new** `thread_id`, so
the previous conversation is gone. (To resume across restarts you'd
need a durable saver and a known thread id.)

## What to read next

→ [`06_structured_output`](../06_structured_output/README.md) — force the LLM to return a typed object.
