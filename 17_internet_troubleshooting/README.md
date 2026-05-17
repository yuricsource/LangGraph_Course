# 17 — Multi-step internet troubleshooting

## What it teaches

A diagnostic ReAct agent that reasons step-by-step through a real-
world troubleshooting tree (ping → router → ISP → logs → restart),
guided by a strong system prompt that constrains tool ordering and
gates the destructive action.

## The graph

`create_react_agent` builds the standard ReAct loop. The system
prompt does the heavy lifting — it tells the model the *order* in
which to call tools and to require evidence before suggesting a
restart.

## Tools

| Tool | Purpose |
|---|---|
| `ping_host(host)` | Latency + loss to a single host |
| `router_status()` | WAN link, throughput, error counters |
| `isp_status()` | Public ISP status page |
| `router_logs(lines)` | Tail of router log |
| `restart_router()` | The "have you tried turning it off and on" — last resort |

In real life you'd point these at your router's HTTP API, a ping
binary, and `curl` for the ISP page.

## Pattern: tool ordering via system prompt

The system prompt constrains the agent to a clinical decision tree:
verify symptoms before suggesting fixes, and never restart without
evidence. This is much cheaper than building a graph with explicit
nodes for each step — but it relies on the model following directions.

## LangGraph concepts re-used

- `create_react_agent` with a `prompt=` system message
- Encoding tool-call *policy* via prompt text

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 17_internet_troubleshooting/troubleshoot.py
```

## Try this

- `My internet feels slow today.`
- `Sites are loading but very slowly.`
- `Nothing works.`

Watch the trace — the agent should hit `ping_host`, `router_status`,
`isp_status`. With the stubbed data it will discover the ISP has a
regional outage and *not* suggest a router restart.

## What to read next

→ [`18_energy_optimization`](../18_energy_optimization/README.md) — structured-output scheduling decisions.
