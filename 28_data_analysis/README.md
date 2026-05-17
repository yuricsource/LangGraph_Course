# 28 — Data analysis pipeline with HITL export

## What it teaches

A multi-stage **data pipeline** as a linear graph: load → clean →
analyze → detect anomalies → write report → human approves export.
Deterministic data manipulation and LLM commentary live side-by-side
in one graph.

## The graph

```
START → load → clean → analyze → anomalies → report → approve_and_export → END
                                                              │
                                                interrupt() ↕ resume
```

## How it works

- `load`/`clean`/`analyze`/`anomalies` are pure Python — fast, deterministic.
- `report` calls the LLM to summarise the numbers in prose.
- `approve_and_export` interrupts so a human sees the numbers and the
  summary before any export ships.

This shape generalises: most "AI-assisted analysis" tools you'll
build look like this — mostly Python, with one LLM step for
narrative and another for review/approval.

## LangGraph concepts re-used

- Linear pipeline of mixed deterministic / LLM nodes
- HITL approval before a side-effect

## Required Ollama models

```bash
ollama pull gemma4
```

## Run it

```bash
.venv/bin/python 28_data_analysis/analyze.py
```

The stubbed dataset has one obvious anomaly (`2026-05-13` with 88
orders vs ~410 avg); expect that row to be flagged.

## What to read next

→ [`29_multi_agent_workflow`](../29_multi_agent_workflow/README.md) — four-agent supervisor.
