# 35 — Adversarial debate (PRO vs CON + judge)

## What it teaches

The classic **two-advocate adversarial** debate pattern: a PRO and a
CON take alternating turns, each backing arguments with **live web
search**, and a JUDGE delivers a structured verdict citing the
stronger side.

Compared to example 34 (collaborative panel), this one is
*adversarial* — each side's job is to win, not to find consensus.

## The graph

```
                       (loop until round ≥ ROUNDS)
                              ▲
START → pro_speak → con_speak ┴──► judge → END
```

## How it works

- `pro_agent` / `con_agent` are sub-ReAct agents with role-specific
  prompts and the `web_search` tool.
- They alternate strictly: PRO → CON → PRO → CON → … for `ROUNDS=2` rounds.
- Each speech is tagged `[PRO #n]` / `[CON #n]` so the next speaker
  can rebut by reference.
- `judge` uses `with_structured_output(Verdict)` to declare
  `pro` / `con` / `tie` plus a two-sentence rationale.

## LangGraph concepts re-used

- Sub-agents as nodes (example 34)
- Conditional loop with a round counter
- Structured verdict at the end

## Required Ollama models

```bash
ollama pull llama3.2:3b   # debaters + judge
```

## Run it

```bash
.venv/bin/python 35_adversarial_debate/debate.py
```

## Try this

- `Remote work increases overall engineering productivity.`
- `LLMs should be trained on copyrighted material.`
- `Companies should disclose model training data publicly.`

You should see each side firing off targeted web searches to find
ammunition before responding.

## What to read next

→ [`36_research_panel_review`](../36_research_panel_review/README.md) — sequential expert review with revisions.
