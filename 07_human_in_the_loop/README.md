# 07 — Human-in-the-loop with `interrupt()`

## What it teaches

How to pause a running graph, hand control back to your application
(usually for human approval), and then resume from exactly the same
point. The mechanism is `interrupt()` inside a node + `Command(resume=...)`
on the next `invoke`.

## The graph

```
START → compose ──► approve_and_send ──► END
                       ↑   ↓
                       └── interrupt() pause, resume with Command(resume=...)
```

## How it works

1. `compose(state)` asks the LLM to draft an email and writes it to
   `state["draft"]`. (`hitl.py:32`)
2. `approve_and_send(state)` calls `interrupt({"question": ..., "draft": ...})`.
   When LangGraph hits an `interrupt`, it **persists the current state**
   via the checkpointer and stops. The payload you pass to `interrupt`
   is returned to the caller. (`hitl.py:45`)
3. The caller checks `result["__interrupt__"]` — if present, the graph
   is paused. We show the draft and ask the user `y/N`. (`hitl.py:84`)
4. We resume by calling `graph.invoke(Command(resume="yes"|"no"), config=thread)`
   on the **same `thread_id`**. The `interrupt()` call inside the node
   "returns" the value you passed to `resume`, and execution continues.
   (`hitl.py:92`)
5. The node uses that value to decide whether to "send" the email or
   record a rejection in `messages`.

## Why a checkpointer is mandatory

Interrupts work by saving the paused state to disk (or memory) and
re-entering the graph from that checkpoint on resume. Without
`builder.compile(checkpointer=...)` LangGraph has nowhere to save the
pause point and `interrupt()` will fail.

## LangGraph concepts introduced

- `from langgraph.types import Command, interrupt`
- The `__interrupt__` key on returned state
- `Command(resume=value)` — feeds `value` back as the return of `interrupt`
- Threads + checkpointers as the substrate for resumable graphs

## Required Ollama models

```bash
ollama pull gemma4   # the email-drafting step doesn't need tool calling
```

## Run it

```bash
.venv/bin/python 07_human_in_the_loop/hitl.py
```

## Try this

- `Ask my landlord when the boiler will be fixed.`   → draft, then approve
- `Tell my team the standup is moved to 11am.`       → reject and watch it not "send"
- `q` to exit

## What to read next

→ [`08_multi_agent_supervisor`](../08_multi_agent_supervisor/README.md) — one LLM picks which sub-agent runs next.
