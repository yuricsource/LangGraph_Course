# 06 — Structured output

## What it teaches

How to make the LLM return a **typed, validated object** instead of a
string. Pydantic defines the schema; `llm.with_structured_output(Schema)`
wires it into the model.

## The graph

```
START → extract → END
```

The graph itself is trivial — the interesting part is what's inside the node.

## How it works

1. Define a `Person(BaseModel)` with typed fields and `Field(description=...)`
   for each. The descriptions become hints the LLM sees. (`structured.py:21`)
2. `structured_llm = llm.with_structured_output(Person)` returns a
   wrapped model. Invoking it returns a `Person` instance, not a string.
   (`structured.py:37`)
3. The `extract` node calls the wrapped model with a plain instruction
   and stuffs the parsed object into `state["person"]`. (`structured.py:40`)
4. The REPL prints each field of the returned `Person` so you can see
   the schema is honored.

## Why use this?

Without structured output you get a string and have to parse/regex it.
With structured output, LangChain handles JSON-schema generation,
prompt formatting, parsing, and validation — you get a Pydantic
object you can pass to the rest of your code.

## LangGraph concepts introduced

- Pydantic `BaseModel` as a schema
- `llm.with_structured_output(Schema)`
- Custom (non-`messages`) state fields holding domain objects

## Notes on the model

This example uses `get_tool_model()` (default `llama3.2:3b`) rather
than `get_chat_model()` (gemma4). In practice gemma4 ignores the
JSON-mode prompt LangChain generates for `with_structured_output`
and returns plain prose like `Person: Alice\nAge: 34`, which fails
parsing. Modern tool-calling models reliably emit valid JSON.

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 06_structured_output/structured.py
```

## Try this

- `Alice is a 34-year-old veterinarian who loves rock climbing and pottery.`
- `Bob plays the cello.`                          → age & occupation come back as `None`
- `Dr. Chen, 52, is a researcher whose hobbies include chess and gardening.`

## What to read next

→ [`07_human_in_the_loop`](../07_human_in_the_loop/README.md) — pause the graph to ask a human.
