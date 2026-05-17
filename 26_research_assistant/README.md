# 26 — Research assistant

## What it teaches

A small **search → extract → synthesise** research pipeline. Uses
structured output to force *atomic* claim extraction (so citations
are traceable), then a prose LLM call to weave the claims into a
synthesis. An `unresolved` list tracks gaps for follow-up.

## The graph

```
START → search → extract → synthesize → END
```

## How it works

1. `search` returns three stubbed papers from `applied_stubs.search_papers`.
2. `extract` runs `with_structured_output(Claims)` per paper and
   accumulates a flat list.
3. `synthesize` asks a chat-only LLM to weave the claims into a
   2-paragraph answer with bracketed citations.
4. A simple keyword check populates `unresolved` for downstream tracking.

## LangGraph concepts re-used

- Nested structured output (`Claims(list[Claim])`)
- Mixing tool-model (for structured extraction) and chat-model (for prose)

## Required Ollama models

```bash
ollama pull llama3.2:3b
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 26_research_assistant/research.py
```

## Try this

- `How do modern attention variants improve long-context retrieval?`
- `What are common failure modes of RAG systems?`

## What to read next

→ [`27_code_review`](../27_code_review/README.md) — review a PR with structured comments.
