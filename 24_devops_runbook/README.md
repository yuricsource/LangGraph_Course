# 24 — DevOps runbook with HITL

## What it teaches

A typical SRE pattern: **gather → diagnose → propose → human approval
→ act**. The LLM diagnoses and proposes, but no destructive
action runs without on-call approval.

## The graph

```
START → gather → diagnose → approve_and_act ──► END
                                  │
                       interrupt() ↕ Command(resume=...)
```

## How it works

1. `gather` collects metrics + recent `api` and `db` logs (stubbed).
2. `diagnose` uses structured output to return `(diagnosis, remediation)`.
3. `approve_and_act` pauses with an interrupt showing the proposed
   action. Only on `yes` is `executed` set to `True`.

In a real system, the body of `approve_and_act` would actually run
the playbook (ssh, terraform apply, kubectl rollout restart, …).
Keeping the action behind a HITL gate is what makes the agent safe to
hook up to production.

## LangGraph concepts re-used

- Structured output (Pydantic `Plan`)
- `interrupt()` + checkpointer for resumable approvals

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 24_devops_runbook/runbook.py
```

## Try this

- `API p95 latency above 2s for 5 minutes`
- `5xx error rate 8% for service api`

The stubbed logs include an `ERROR upstream timeout after 30s` and
`ERROR connection pool exhausted` line, so the diagnosis usually
points at the DB.

## What to read next

→ [`25_iot_monitoring`](../25_iot_monitoring/README.md) — anomaly detection → ticket workflow.
