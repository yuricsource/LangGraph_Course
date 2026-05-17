# 31 — Multi-Ollama routing across machines

## What it teaches

How to route different **nodes of one graph** to **different Ollama
servers** on different machines — useful when you have:

- a small fast box (Pi, NUC) good for routing/classification
- a beefy GPU box for heavy generation
- a separate machine for a specialist model

Each node calls a different IP via `ollama_at(base_url, model)`.

## The graph

```
START → router (machine A) → generator (machine B) → critic (machine C) → END
```

## How to point each node at a different host

Each node reads its endpoint from an env var. Defaults fall back to
the shared `OLLAMA_BASE_URL`, so the example runs end-to-end on a
single Ollama too.

```bash
export ROUTER_URL=http://192.168.1.133:11434  ROUTER_MODEL=llama3.2:3b
export GENERATOR_URL=http://192.168.1.150:11434 GENERATOR_MODEL=llama3.1:latest
export CRITIC_URL=http://192.168.1.160:11434  CRITIC_MODEL=gemma4:latest
```

`config.py` exposes `ollama_at(url, model)` — a one-liner factory
that builds a `ChatOllama` pointed at any host.

## Why split?

- **Latency tiering** — routing decisions need to be cheap; heavy
  generation can sit behind a slower link.
- **Specialised models** — a fine-tuned classifier on box A, a long-
  context generator on box B.
- **GPU sharing** — only the generator box needs the GPU.

## LangGraph concepts re-used

- `StateGraph` linear pipeline
- Per-node LLM client construction (no global singleton)
- Structured output for the router

## Required Ollama models (default: all on the same host)

```bash
ollama pull llama3.2:3b   # router
ollama pull gemma4        # generator + critic (defaults)
```

## Run it

```bash
.venv/bin/python 31_multi_ollama_routing/multi_ollama.py
```

The script prints `[node @ url / model]` before each LLM call so you
can see which box is doing what.

## What to read next

→ [`32_http_served_graph`](../32_http_served_graph/README.md) — turn a whole graph into a microservice.
