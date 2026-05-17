# 33 — Agent-as-tool over the network

## What it teaches

A local **orchestrator** ReAct agent has a tool that, instead of
running Python, **POSTs to a different LangGraph running on another
machine**. That remote graph is a specialised "code expert".

This is how you compose agents across services: each agent owns its
own deployment, model, and prompt; orchestration happens over HTTP.

## Files

- `expert_server.py` — FastAPI service that serves a "code expert"
  graph (only answers programming questions).
- `orchestrator.py` — Local ReAct agent with two tools:
  `get_time()` (local) and `ask_code_expert(question)` (remote HTTP call).

## How it works

```
user → orchestrator (machine A) ──┬─► get_time()  (local)
                                  └─► ask_code_expert(q)
                                          │
                                          └─► expert_server (machine B)
                                                  │
                                                  └─► ChatOllama on Ollama box
```

The orchestrator's tool `ask_code_expert` is just an HTTP POST. As
far as the parent ReAct agent is concerned, it's an ordinary tool.

## Run it

**Terminal 1 — expert** (can be a different machine):
```bash
.venv/bin/python 33_agent_as_tool/expert_server.py
# listens on 0.0.0.0:8001 by default — set PORT to change
```

**Terminal 2 — orchestrator**:
```bash
.venv/bin/python 33_agent_as_tool/orchestrator.py
# defaults to http://127.0.0.1:8001 — set EXPERT_URL for remote
```

## Try this

- `What time is it?` — uses the local `get_time` tool only.
- `What's the difference between a list and a tuple in Python?` —
  orchestrator should call `ask_code_expert`; the answer comes from
  the remote server.
- `What is the capital of France?` — orchestrator should still call
  the expert; the expert returns `OUT_OF_SCOPE:` and the orchestrator
  reports that back.

## Why not just use one big agent?

- Each service can be sized differently — the expert can run a
  larger model on a GPU box, the orchestrator on a cheap CPU box.
- Different teams own different services.
- Per-service deployment, scaling, monitoring.
- The expert's prompt and model can be updated without redeploying
  the orchestrator.

## LangGraph concepts re-used

- `create_react_agent` with custom tools (example 04)
- A tool whose body is an HTTP call instead of pure Python

## Required Ollama models

```bash
ollama pull gemma4        # expert
ollama pull llama3.2:3b   # orchestrator (tool-calling)
```

## What to read next

→ [`34_debate_product_launch`](../34_debate_product_launch/README.md) — three roles arguing, with live web search.
