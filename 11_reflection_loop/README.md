# 11 — Reflection / self-critique loop

## What it teaches

The **reflection** pattern: a generator LLM writes a draft; a critic
LLM reviews it; if the critic isn't satisfied, the critique is fed
back to the generator for a revision. Loop until the critic approves
or you hit a max-iterations cap.

## The graph

```
START → generator → reflector ──┐
            ▲                    │
            │  (if not approved) │
            └────────────────────┘
                                  │
                                  └──► END (if approved or iteration ≥ MAX_ITERATIONS)
```

## How it works

1. **State** carries: the original task, the latest draft, the latest
   critique, an `approved` flag, and an `iteration` counter.
2. **`generator`** writes the first draft. On subsequent calls it
   gets the previous draft + critique and revises. (`reflection.py:36`)
3. **`reflector`** uses `with_structured_output(Critique)` to return
   a `(approved: bool, critique: str)` pair. The Pydantic schema
   stops the LLM from forgetting to say yes or no. (`reflection.py:50`)
4. **`keep_going`** ends the graph when `approved` is True **or**
   when we've already done `MAX_ITERATIONS=3` rounds — the iteration
   cap is essential, otherwise a stubborn critic can loop forever.
   (`reflection.py:62`)

## Why the iteration cap matters

LLM critics often nitpick. Without `MAX_ITERATIONS` the loop can
oscillate (rewrite → "now too short" → expand → "now too verbose").
A small cap (2-4) catches most real wins without runaway loops.

## LangGraph concepts introduced

- The reflection pattern
- Loops with **two** exit conditions combined in a single selector
- An explicit iteration counter inside the state schema

## Required Ollama models

```bash
ollama pull gemma4               # generator
ollama pull llama3.2:3b          # critic (uses with_structured_output)
```

The generator uses `OLLAMA_CHAT_MODEL`; the critic uses `OLLAMA_TOOL_MODEL`
because `with_structured_output` needs reliable JSON emission and
gemma4 doesn't deliver it.

## Run it

```bash
.venv/bin/python 11_reflection_loop/reflection.py
```

## Try this

- `Explain transformers (the neural network) in one paragraph for a high-schooler.`
- `Write a six-line poem about deadlines.`
- `Summarize the plot of Hamlet in exactly three sentences.`

Watch the trace — you'll see `[draft #1]` → `[reflector → REVISE]` →
`[draft #2]` → either another REVISE or `APPROVED`.

## What to read next

→ [`12_subgraphs`](../12_subgraphs/README.md) — compose graphs out of subgraphs.
