# LangGraph Crash Course (Ollama edition)

A complete, runnable, **36-example** course that takes you from a
single-node chatbot all the way up to multi-agent debates with live
web search and HTTP-served graphs deployed across machines. Every
example runs locally against an [**Ollama**](https://ollama.com)
server — no API keys, no cloud calls.

The course was built on top of the user's original minimal example
at `../langgraph-lab/ll_test.py` and re-uses the same
`StateGraph` + `ChatOllama` shape so the progression feels familiar
the whole way through.

---

## Table of contents

1. [Why this exists](#why-this-exists)
2. [The three tracks](#the-three-tracks)
3. [Setup](#setup)
4. [Running examples](#running-examples)
5. [Running tests](#running-tests)
6. [Track A — Core patterns (01–12)](#track-a--core-patterns-0112)
7. [Track B — Applied agents (13–30)](#track-b--applied-agents-1330)
8. [Track C — Distributed + debate (31–36)](#track-c--distributed--debate-3136)
9. [Design notes and gotchas](#design-notes-and-gotchas)
10. [Troubleshooting](#troubleshooting)
11. [Repo layout](#repo-layout)

---

## Why this exists

Most LangGraph tutorials online either show a single tiny chatbot or
jump straight to massive production patterns. There's a gap in the
middle — the place where you go from "I can call an LLM" to "I'm
running a multi-agent system with HITL, memory, and tool calls."

This crash course fills that gap. Every example is:

- **Self-contained** — one folder, one script, one README. No
  cross-imports between examples except for the shared `config.py`
  (LLM factories) and `applied_stubs.py` (fake external systems).
- **Runnable end-to-end against a single Ollama** — even the
  distributed examples work on one host (using `127.0.0.1`); the
  structure shows you where to plug in real IPs.
- **Tested** — `tests/` exercises every example against the live
  Ollama server. Pytest auto-skips when the server is unreachable.
- **Reading-friendly** — each per-example README has an ASCII graph
  diagram, a walkthrough of what each node does, and at least two
  prompts to try.

---

## The three tracks

### Track A — Core patterns (01–12)

Teaches the **LangGraph primitives** one at a time. Each example
introduces exactly one new concept on top of the previous one. Read
in order if you're new to LangGraph; jump around if you already know
the basics. ([details below](#track-a--core-patterns-0112))

### Track B — Applied agents (13–30)

**Combines** those primitives into realistic domain agents — smart
home, DevOps, code review, customer support, data analysis, IoT
monitoring, and more. All external systems (Home Assistant, email,
GitHub, etc.) are **stubbed in `applied_stubs.py`** so each example
runs offline against just Ollama. Swap a stub for a real adapter to
deploy. ([details below](#track-b--applied-agents-1330))

### Track C — Distributed + debate (31–36)

**Spreads agents across machines and processes**, and introduces
**live DuckDuckGo web search** for grounding arguments in fresh
information. Includes a microservice pattern (FastAPI-served graph),
agent-as-tool over HTTP, and three different multi-agent debate
formats. ([details below](#track-c--distributed--debate-3136))

---

## Setup

- **Python 3.12** required.
- **An Ollama server** reachable from this machine. The default URL
  is `http://192.168.1.133:11434`; override with `OLLAMA_BASE_URL`.

```bash
cd /langGraphTests/LangGraphCrashCourse
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # only needed if you want to override defaults
```

Pull the models the examples expect:

```bash
ollama pull gemma4               # chat-only examples
ollama pull llama3.2:3b          # tool-calling / structured-output (~2 GB)
ollama pull nomic-embed-text     # the RAG example
# optional, higher-quality tool calling:
ollama pull llama3.1
```

`config.py` reads these env vars (defaults shown):

| Var | Default | Used by |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://192.168.1.133:11434` | every example |
| `OLLAMA_CHAT_MODEL` | `gemma4:latest` | chat-only examples |
| `OLLAMA_TOOL_MODEL` | `llama3.2:3b` | anything with tools or structured output |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | RAG (example 10) |
| `OLLAMA_KEEP_ALIVE` | `10m` | tells Ollama to keep models hot in RAM |

For example 31 (multi-Ollama routing) there are also `ROUTER_URL`,
`GENERATOR_URL`, `CRITIC_URL` (+ matching `*_MODEL` vars).

---

## Running examples

Every example is an interactive REPL. Run from the **crash-course root**
(not from inside the subfolder):

```bash
.venv/bin/python 01_basic_chatbot/chatbot.py
```

Type `q`, `quit`, or `exit` to leave.

The distributed examples 32 and 33 are two-process: one terminal runs
the server, another runs the client. Their READMEs explain this.

---

## Running tests

Three test files in `tests/`:

| File | Covers |
|---|---|
| `tests/test_examples.py` | Core patterns 01–12 |
| `tests/test_applied.py`  | Applied agents 13–30 |
| `tests/test_distributed.py` | Distributed + debate 31–36 |

```bash
.venv/bin/pytest tests/ -v                  # everything (~45–60 min)
.venv/bin/pytest tests/test_examples.py -v  # just the core 12
.venv/bin/pytest tests/test_distributed.py::test_31_three_nodes_run -v
```

Tests are skipped automatically when Ollama is unreachable or a
required model isn't installed (e.g. `requires_model("llama3.2")`).

The tests run against the **real Ollama** for an honest signal — but
to keep the debate tests deterministic, `tests/test_distributed.py`
monkey-patches the `DDGS` class so web searches return canned hits.

---

## Track A — Core patterns (01–12)

### 01 — `01_basic_chatbot/chatbot.py`
**The smallest useful LangGraph.** One node, one edge, `add_messages`
reducer. Foundation for everything else — the loop you saw in the
original `ll_test.py` cleaned up to share the rest of the course's
shape.

### 02 — `02_streaming_chatbot/chatbot.py`
**Token streaming.** Same graph as 01 but consumes via
`graph.stream(..., stream_mode="messages")`, so tokens print as soon
as Ollama produces them. Shows the difference between graph-step
events and token-level events.

### 03 — `03_conditional_routing/routing.py`
**Branching.** A router node classifies the user's message as
`math` / `translate` / `chat`, then `add_conditional_edges`
dispatches to one of three specialist nodes with their own system
prompts.

### 04 — `04_tool_calling_react/react_agent.py`
**The prebuilt ReAct agent.** `langgraph.prebuilt.create_react_agent`
gives you the canonical reason-act loop in one line. Two Python
tools: `calculator` and `current_time`. Watch the trace to see the
model decide when to call a tool.

### 05 — `05_memory_checkpointer/memory.py`
**Persistent chat across turns.** Adds `MemorySaver` as a
checkpointer; each call passes a `thread_id` so the graph reloads
its state automatically. Swap to `SqliteSaver` for durability.

### 06 — `06_structured_output/structured.py`
**Typed extraction.** `llm.with_structured_output(Person)` forces
the model to return a Pydantic object, not a string. Uses the
**tool model** (llama3.2:3b) — gemma4 doesn't reliably emit JSON.

### 07 — `07_human_in_the_loop/hitl.py`
**Pause and resume.** A `sensitive_action` node calls `interrupt()`
to show a draft email to the human. The caller resumes with
`Command(resume="yes")`. Requires a checkpointer.

### 08 — `08_multi_agent_supervisor/supervisor.py`
**Supervisor pattern.** One LLM routes between `researcher` and
`writer` workers using structured-output `Route`. A **turn cap**
(`MAX_TURNS=3`) forces `FINISH` deterministically when small LLMs
forget to emit it — the standard production safety net.

### 09 — `09_plan_and_execute/plan_execute.py`
**Plan → execute → replan.** A planner LLM emits a numbered plan, an
executor performs each step one at a time, a replanner inspects
remaining work and either updates the plan or sets the final answer.
Uses **two different structured-output schemas** (`Plan`, `Replan`).

### 10 — `10_rag_agent/rag.py`
**Retrieval-Augmented Generation.** Tiny in-memory vector store of
five unusual-animal facts, embedded via
`OllamaEmbeddings('nomic-embed-text')`. Retrieve top-k → stuff into
prompt → cite sources. Includes a "refuse if not in context" test
case (Mona Lisa).

### 11 — `11_reflection_loop/reflection.py`
**Self-critique.** Generator writes a draft; critic uses structured
output to set `approved: bool` + a critique; if not approved, the
loop iterates. Capped at `MAX_ITERATIONS=3` to prevent runaway loops.

### 12 — `12_subgraphs/subgraphs.py`
**Composition.** A parent graph contains a child subgraph as one of
its nodes. State maps by **shared field name** between the two
schemas. The child's internal scratchpad (`cleaned`) is invisible to
the parent.

---

## Track B — Applied agents (13–30)

Each one combines multiple core patterns. All external dependencies
are stubbed in [`applied_stubs.py`](applied_stubs.py).

### 13 — `13_smart_home_orchestration/`
"The house feels hot" → ReAct agent inspects temp / weather / solar
/ prices via tools, then decides between closing blinds, running AC,
or waiting. Tools call `hass_call_service` (a stub for Home Assistant
service calls).

### 14 — `14_home_assistant_supervisor/`
A supervisor LLM routes between a Home-Assistant direct-call agent
and a Node-RED flow trigger. Whichever wins, the proposed action is
shown to the human via `interrupt()` before any service fires.

### 15 — `15_safety_aware_automation/`
"Turn off everything" → a chain of deterministic safety gates
(oven on? garage open? pets home?) marks devices as `safe` or
`blocked`. **No LLM in the safety chain** — safety-critical
decisions are auditable Python.

### 16 — `16_human_approval_unlock/`
"Unlock for the cleaner" → three independent checks (calendar window,
camera person detection, known phone at home) gather evidence, then a
single HITL approval gate decides. No LLM at all.

### 17 — `17_internet_troubleshooting/`
ReAct agent with `ping_host`, `router_status`, `isp_status`,
`router_logs`, `restart_router`. The system prompt constrains the
agent to verify before suggesting fixes.

### 18 — `18_energy_optimization/`
Given solar / battery / prices / forecast, emit a structured
`Schedule(decisions=[Decision])` saying when to run each appliance.
Pure "thinking" graph — no side effects.

### 19 — `19_morning_routine/`
Branch on weekday / weekend / holiday — pure-Python classifier (no
LLM) into three specialist routines (lights, blinds, coffee,
playlist, etc.).

### 20 — `20_security_incident/`
Motion event → gather evidence → classify as
`false_alarm`/`suspicious`/`verified_intrusion` (structured output)
→ graded response (do nothing / lights / lights+siren+email).

### 21 — `21_personal_assistant_memory/`
ReAct prebuilt + `MemorySaver` + tools (`show_calendar`,
`show_inbox`). Remembers preferences across turns of one thread.

### 22 — `22_email_triage/`
Queue-driven loop: for each email → classify urgency (structured)
→ draft reply → HITL approve → send (or decline) → next email.

### 23 — `23_customer_support/`
Fetch ticket → look up account → KB search → propose reply with
self-rated confidence; below `0.7` → escalate to the CSM. Pattern
for "trust the LLM, but verify".

### 24 — `24_devops_runbook/`
Alert → gather metrics + logs → diagnose with structured
`(diagnosis, remediation)` → HITL approval → only then "act".
Pattern for safe SRE automation.

### 25 — `25_iot_monitoring/`
Sensor anomaly: read recent values + thresholds (deterministic) →
classify trend (LLM, structured) → open maintenance ticket if
`critical`.

### 26 — `26_research_assistant/`
Search papers → extract atomic claims (`with_structured_output`) →
synthesise with citations. Demonstrates **nested structured output**
(`Claims(items=[Claim])`).

### 27 — `27_code_review/`
Reads stubbed PR diffs → structured `Review(comments=[Comment])`
with severity + confidence → only comments with `confidence >= 0.6`
get "posted". Pattern: **filter by self-rated confidence**.

### 28 — `28_data_analysis/`
load → clean → analyze → detect_anomalies → report → **HITL
approve** export. Mixed pipeline of deterministic Python and LLM
commentary.

### 29 — `29_multi_agent_workflow/`
Four-role supervisor: planner / researcher / executor / critic. The
supervisor routes; once the critic emits "APPROVE..." the run ends.
Turn cap = 6.

### 30 — `30_long_running_durable/`
Multi-step onboarding (name → email → preferences → confirm) using
`SqliteSaver`. Process can be killed mid-flow and resumed by passing
the same `thread_id` after restart — **durable execution**.

---

## Track C — Distributed + debate (31–36)

### 31 — `31_multi_ollama_routing/`
**Per-node Ollama servers.** Each node in the graph talks to a
(potentially) different Ollama instance: a router on a fast Pi, a
generator on a GPU box, a critic somewhere else. `config.py` exposes
`ollama_at(url, model)` so any node can be pointed at any host. Env
vars `ROUTER_URL` / `GENERATOR_URL` / `CRITIC_URL` (+ matching
`*_MODEL` vars) control which IP each node hits.

### 32 — `32_http_served_graph/`
**Graph as a microservice.** `server.py` wraps a compiled graph in a
FastAPI app exposing `POST /invoke` and `GET /health`. `client.py`
is a CLI client that POSTs to `$SERVER_URL`. Default port is `8000`.
Run server on machine A, client on machine B — same pattern any
production deployment uses.

### 33 — `33_agent_as_tool/`
**Cross-machine agent composition.** A local orchestrator ReAct
agent has a tool `ask_code_expert(question)` that HTTP-POSTs to a
separate FastAPI service (`expert_server.py`) running a different
graph elsewhere. The expert can use a bigger model on a GPU box;
the orchestrator can be cheap. Each service has its own deployment,
prompt, and lifecycle.

### 34 — `34_debate_product_launch/`
**Three roles + moderator + live web search.** CEO / CTO / CMO each
argue about a product launch. Each role is its own `create_react_agent`
sub-agent and can call `web_search(query)` (live DuckDuckGo) to back
up arguments with real data. A moderator picks who speaks; a turn
cap = 6 forces a wrap-up; a summariser writes the closing memo.

### 35 — `35_adversarial_debate/`
**PRO vs CON + judge.** Classic two-advocate format. PRO and CON
alternate over `ROUNDS=2` rounds, each with live web search for
ammunition. A JUDGE uses `with_structured_output(Verdict)` to declare
`pro` / `con` / `tie` plus a two-sentence rationale.

### 36 — `36_research_panel_review/`
**Sequential review with revisions.** Three specialists (technical /
ethics / business) review a proposal in order; after each review the
**author LLM rewrites** the proposal in light of the latest feedback.
The end state holds the fully-revised proposal plus the full review
trail. Each specialist can do its own web search.

---

## Design notes and gotchas

These are the things that bit me building the course, written down
so they don't bite the reader.

- **gemma4 doesn't do structured output.** Anywhere you use
  `llm.with_structured_output(Schema)`, use `get_tool_model()`
  (llama3.2:3b or larger). gemma4 returns text like
  `Person: Alice\nAge: 34` which fails JSON parsing.
- **Small LLMs forget to emit FINISH.** The supervisor pattern in
  examples 08 and 29 carries a `turns: int` field in state and
  *forces* `FINISH` once the cap is hit. Don't trust the model alone.
- **Ollama model swaps are slow.** Loading an 8B Q4 model into RAM
  takes 30+ seconds. `config.py` sets `keep_alive=10m` on every
  `ChatOllama` so models stay resident — vital when a single test
  invokes multiple LLMs.
- **Safety checks shouldn't be LLM-only.** Example 15 puts an LLM in
  front of the safety gates for intent parsing, but the gates
  themselves are pure Python — auditable, testable, never silently
  changes.
- **HITL needs a checkpointer.** `interrupt()` persists state and
  exits the graph; `Command(resume=...)` re-enters it. Without a
  checkpointer there's nowhere to save the pause point.
- **From-imports break monkeypatching.** Several test fixtures patch
  the imported name in the *example module's* namespace (e.g.
  `monkeypatch.setattr(mod, "DDGS", ...)`), not the source module —
  because `from ddgs import DDGS` binds the name locally.
- **`create_react_agent` is moving.** It's currently in
  `langgraph.prebuilt` but is being moved to `langchain.agents`
  (LangGraph V1.0 deprecation). The course keeps the old import to
  avoid pulling in the full `langchain` package; expect a one-line
  swap when LangGraph V2 lands.

---

## Troubleshooting

- **`ConnectError` / connection refused** — `OLLAMA_BASE_URL` is
  wrong or the server is down. `curl -s $OLLAMA_BASE_URL/api/tags`
  should list installed models.
- **Tool-calling examples ignore tools** — `gemma4` doesn't emit
  tool calls. Set `OLLAMA_TOOL_MODEL=llama3.2:3b` (or larger).
- **`OutputParserException: Invalid json output: Person: Alice…`** —
  see "gemma4 doesn't do structured output" above. Switch the
  failing example to `get_tool_model()`.
- **RAG errors on embeddings** — `ollama pull nomic-embed-text`.
- **`ModuleNotFoundError: config`** — run scripts from the
  crash-course root, not from inside a subfolder.
- **First invocation is very slow** — Ollama is loading the model.
  Subsequent calls within `OLLAMA_KEEP_ALIVE` are fast.
- **Debates take 10+ minutes** — they make many LLM calls (each
  sub-agent does at least one search + one answer per turn). Their
  test timeouts are set to 1500s for this reason.

---

## Repo layout

```
LangGraphCrashCourse/
├── README.md                  # this file
├── requirements.txt
├── .env.example
├── config.py                  # shared Ollama factories (get_chat_model, etc.)
├── applied_stubs.py           # fake HASS / inbox / GitHub / sensors
│
├── 01_basic_chatbot/          # Track A — Core patterns
├── 02_streaming_chatbot/
├── 03_conditional_routing/
├── 04_tool_calling_react/
├── 05_memory_checkpointer/
├── 06_structured_output/
├── 07_human_in_the_loop/
├── 08_multi_agent_supervisor/
├── 09_plan_and_execute/
├── 10_rag_agent/
├── 11_reflection_loop/
├── 12_subgraphs/
│
├── 13_smart_home_orchestration/   # Track B — Applied agents
├── 14_home_assistant_supervisor/
├── 15_safety_aware_automation/
├── 16_human_approval_unlock/
├── 17_internet_troubleshooting/
├── 18_energy_optimization/
├── 19_morning_routine/
├── 20_security_incident/
├── 21_personal_assistant_memory/
├── 22_email_triage/
├── 23_customer_support/
├── 24_devops_runbook/
├── 25_iot_monitoring/
├── 26_research_assistant/
├── 27_code_review/
├── 28_data_analysis/
├── 29_multi_agent_workflow/
├── 30_long_running_durable/
│
├── 31_multi_ollama_routing/    # Track C — Distributed + debate
├── 32_http_served_graph/
├── 33_agent_as_tool/
├── 34_debate_product_launch/
├── 35_adversarial_debate/
├── 36_research_panel_review/
│
└── tests/
    ├── __init__.py
    ├── conftest.py             # shared fixtures, requires_ollama, requires_model
    ├── test_examples.py        # tests for Track A (01–12)
    ├── test_applied.py         # tests for Track B (13–30)
    └── test_distributed.py     # tests for Track C (31–36)
```

Each numbered folder has exactly two files: the script and a per-folder
`README.md`. Open the folder's README to see the graph diagram, the
node-by-node walkthrough, the required Ollama models, the exact run
command, and a few prompts to try.

Happy graphing.
