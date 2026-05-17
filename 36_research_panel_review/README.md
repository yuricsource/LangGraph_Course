# 36 — Research panel review with revisions

## What it teaches

A **sequential expert review** pipeline: three specialists (technical,
ethics, business) critique a proposal in turn. After each critique
the **author** revises the proposal in light of that feedback —
so the next reviewer sees a stronger version. The end state holds
the fully-revised proposal plus the full review trail.

Compared to the parallel debates (34, 35), this is the **iterative
improvement** pattern.

## The graph

```
START → technical → revise1 → ethics → revise2 → business → revise3 → finalize → END
```

Each `revise*` node is the same author function — it just runs after
the latest reviewer.

## How it works

- Each specialist is a sub-ReAct agent with `web_search` so they can
  cite recent papers/regulations/market facts.
- `revise` is a single LLM call that rewrites the proposal in light
  of the latest review.
- The state's `proposal` field is overwritten each round; the
  `messages` list keeps the audit trail of reviews and revision
  markers.

## Pattern: progressive refinement

This pattern is much closer to real research review (NeurIPS-style
reviewer rounds) than a debate. Use when you have:

- a written artefact (paper, spec, RFC) to improve
- a few orthogonal review angles
- the ability to revise between reviews

## LangGraph concepts re-used

- Linear pipeline with repeated revision nodes
- Live web search inside each specialist (examples 34 / 35)
- State field overwriting (the `proposal` is replaced each revise)

## Required Ollama models

```bash
ollama pull llama3.2:3b   # specialists
ollama pull gemma4        # author
```

## Run it

```bash
.venv/bin/python 36_research_panel_review/panel.py
```

Type `demo` to use a built-in sample proposal (an RAG over private
docs + scraped competitor sites — has obvious technical/legal/business
issues), or paste your own.

## What to read next

You've reached the end of the crash course. The top-level
[`README.md`](../README.md) has the full index — remix freely.
