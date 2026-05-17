# 27 — Code review with structured comments

## What it teaches

Use **structured output + a confidence threshold** to filter LLM PR
comments. Only confident comments get "posted"; low-confidence
nitpicks are silently dropped. This keeps signal-to-noise high on
real review traffic.

## The graph

```
START → fetch → review → post → END
```

## How it works

1. `fetch` returns the stubbed list of changed files (one of which
   contains a plaintext-password compare — the blocker).
2. `review` formats the diffs (+ linter output) and asks
   `with_structured_output(Review)` for a list of `Comment(file, severity, confidence, body)`.
3. `post` keeps only comments with `confidence >= 0.6`.

## Pattern: filter by confidence

The threshold knob is a one-line change in real life — start lenient,
look at false-positive rate, tighten. Cheaper than fine-tuning.

## LangGraph concepts re-used

- Structured output with a `Literal` severity field
- Self-reported confidence as a routing/filter signal

## Required Ollama models

```bash
ollama pull llama3.2:3b
```

## Run it

```bash
.venv/bin/python 27_code_review/review.py
```

## Try this

Press Enter. The diff for `src/auth/login.py` contains a plaintext
password comparison; expect a **blocker** comment.

## What to read next

→ [`28_data_analysis`](../28_data_analysis/README.md) — pipeline with HITL on export.
