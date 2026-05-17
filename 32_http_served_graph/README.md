# 32 — HTTP-served LangGraph (microservice pattern)

## What it teaches

Wrap a compiled LangGraph in **FastAPI** so it can run as a network
service. Any client — on the same box, on another VM, or via a load
balancer — can POST JSON to `/invoke` and get a JSON reply.

This is the standard production deployment shape: each agent is its
own service with a stable HTTP contract.

## Files

- `server.py` — FastAPI app exposing `POST /invoke` and `GET /health`.
- `client.py` — Minimal CLI that calls `/invoke`.

## How it works

1. `server.py` builds a tiny `chatbot` graph (same shape as example 01).
2. `app.post("/invoke")` parses an `InvokeRequest`, calls
   `graph.invoke(...)`, returns the last message as JSON.
3. `client.py` POSTs to `$SERVER_URL/invoke` via `httpx`.

## Run it

**Terminal 1** (server):
```bash
.venv/bin/python 32_http_served_graph/server.py
# listens on 0.0.0.0:8000 — set PORT=8123 to change
```

**Terminal 2** (client, same machine):
```bash
.venv/bin/python 32_http_served_graph/client.py
```

**Different machine:** set `SERVER_URL=http://<server-ip>:8000`
before running `client.py`. Make sure the server's port is reachable.

## Production notes

- Add auth (API key or OAuth) on the FastAPI app.
- Stream tokens with `graph.stream(..., stream_mode="messages")` and
  FastAPI `StreamingResponse` for ChatGPT-style live output.
- Use `langgraph dev` / `langgraph serve` instead of hand-rolled
  FastAPI when you want first-class threading, persistence, and a
  studio UI.

## LangGraph concepts re-used

- Re-using the example-01 chat graph
- Treating a `graph` object as a callable service backend

## Required Ollama models

```bash
ollama pull gemma4
```

## What to read next

→ [`33_agent_as_tool`](../33_agent_as_tool/README.md) — let an agent CALL this server as a tool.
