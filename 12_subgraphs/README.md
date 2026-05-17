# 12 — Subgraphs

## What it teaches

How to compose a parent graph out of smaller, independently-compiled
subgraphs. Each subgraph has its own state schema; LangGraph
auto-maps **shared field names** between the parent and child states.
Internal fields of the child stay private.

## The graph

```
PARENT:  START → fetch → summarize ──(subgraph)──→ publish → END
                              │
                              └──► CHILD: START → clean → condense → format → END
```

## How it works

1. **Child subgraph** (`SummarizeState`) has three fields:
   - `text`    — input (the article to summarize)
   - `cleaned` — internal scratchpad
   - `summary` — output (the polished TL;DR)
   The child is built and `.compile()`d into `summarize_subgraph`.
   (`subgraphs.py:55`)
2. **Parent graph** (`ParentState`) has its own fields:
   - `topic`, `text`, `summary`, `published`.
   Note that `text` and `summary` are **shared names** with the child.
3. **The subgraph is passed as a node**:
   `builder.add_node("summarize", summarize_subgraph)`. (`subgraphs.py:90`)
4. When the parent runs `summarize`, LangGraph:
   - looks at the parent state, copies fields whose names match the
     child's input schema (`text` here) into the child,
   - runs the child to completion,
   - copies the child's output fields back to the parent if the names
     match (`summary` here).
   - The child's `cleaned` field never appears in the parent — it's private.

## When to use subgraphs

- The same multi-step process is reused in several places.
- A team owns a self-contained pipeline (search, ingestion,
  evaluation, …) that other graphs need to call.
- You want to isolate state so the parent doesn't get cluttered with
  intermediate scratchpads.

## LangGraph concepts introduced

- A `.compile()`d graph used as a node in another `StateGraph`
- Automatic state mapping by **field name** between parent and child
- Schema isolation (the child's private fields don't leak up)

## Required Ollama models

```bash
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 12_subgraphs/subgraphs.py
```

## Try this

- `the history of pizza`
- `why volcanoes erupt`
- `how a CPU executes an instruction`

You'll see the full article (from `fetch`), the summary produced by
the subgraph, and the final "published" version. The subgraph's
`cleaned` field is invisible in the parent's result — it's child-only state.

## What to read next

Loop back to the top: [`README.md`](../README.md), or remix any of
these patterns. Common combinations: RAG + ReAct (give the agent a
`search_docs` tool backed by example 10), HITL + supervisor (pause
before routing decisions), plan-and-execute + tools (planner emits
tool-call steps).
