# 34 — Product-launch debate (3 roles + moderator + live web search)

## What it teaches

A **collaborative multi-agent debate** where each role can do its own
**live DuckDuckGo searches** mid-argument to back up claims with real
data. A moderator picks who speaks next; a summariser writes the
final note.

## The graph

```
START → moderator ─┬─► ceo (sub-ReAct + web_search) ─┐
                   ├─► cto (sub-ReAct + web_search) ─┤  (all loop to moderator)
                   └─► cmo (sub-ReAct + web_search) ─┘
                   ▲                                  │
                   └──────────────────────────────────┘
moderator → FINISH → summarize → END
```

## How it works

- Each role (CEO/CTO/CMO) is its own `create_react_agent` *sub-agent*
  with a role-specific system prompt and access to `web_search`.
- The moderator (top-level node) uses structured output to pick the
  next speaker. Turn cap = 6.
- Each speaker tags its message with `[CEO]` / `[CTO]` / `[CMO]` so
  later turns can address each other by role.
- After `FINISH`, the summariser produces a three-paragraph note.

## Live web search via DuckDuckGo

`web_search(query)` uses `ddgs.DDGS().text(...)` — no API key, returns
up to 5 results as `{title, snippet, url}`. Each role decides
*itself* what to search for during its turn.

## LangGraph concepts re-used

- Supervisor pattern with structured-output routing (08, 29)
- Sub-agents (ReAct) as graph nodes — composition
- Turn cap as safety net
- Live tool calls hitting the public internet

## Required Ollama models

```bash
ollama pull llama3.2:3b   # speakers + moderator
ollama pull gemma4        # summariser
```

## Run it

```bash
.venv/bin/python 34_debate_product_launch/debate.py
```

## Try this

- `Should we launch an AI coding assistant for enterprises in Q3?`
- `Should we discontinue our flagship product and pivot to mobile?`
- `Build vs buy: in-house RAG infra or a vendor like Pinecone?`

You should see each role actually calling `web_search` for relevant
context (recent product launches, competitor pricing, etc.) before
arguing.

## What to read next

→ [`35_adversarial_debate`](../35_adversarial_debate/README.md) — pro vs con + judge.
