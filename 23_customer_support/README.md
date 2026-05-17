# 23 — Customer support triage

## What it teaches

A "**propose with confidence**" pattern. The LLM emits a reply *and*
a self-rated confidence; a deterministic threshold (0.7) decides
whether to send the auto-reply or escalate to a human CSM with the
draft attached.

## The graph

```
START → fetch → account → kb → propose ─┬─► reply    ─► END
                                        └─► escalate ─► END
```

## How it works

1. `fetch`/`account`/`kb` populate the context (ticket, account info,
   knowledge-base hits) using the stubs.
2. `propose` uses `with_structured_output(FixProposal)` so the LLM
   returns `{proposal, confidence}` — a typed pair.
3. The `route` selector branches on `confidence >= 0.7`.

## Why self-reported confidence?

Self-reported confidence isn't perfectly calibrated, but for a hand-
off threshold it's a useful signal that costs one extra field in the
schema. Combine with deterministic rules (`open_tickets > 3` → always
escalate) for stronger gating.

## LangGraph concepts re-used

- Sequential context-building nodes (`fetch → account → kb`)
- Structured output + threshold-based routing

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 23_customer_support/support.py
```

## Try this

- `T-12345` — any ticket id is fine; the stub always returns the same
  CSV-export issue. The KB stub returns two relevant articles, so the
  LLM should produce a high-confidence reply.

## What to read next

→ [`24_devops_runbook`](../24_devops_runbook/README.md) — alert diagnosis with HITL.
