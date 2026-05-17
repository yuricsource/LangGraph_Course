"""27 — Code review with structured comments.

Iterates over a PR's changed files (stubbed) and asks the LLM to
produce structured review comments. Each comment has a severity and
a confidence. Only comments above the confidence threshold are
'posted' (printed) to the PR.
Run from the crash-course root:  python 27_code_review/review.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model
from applied_stubs import pr_changed_files, run_linter


CONFIDENCE_THRESHOLD = 0.6


class Comment(BaseModel):
    file: str
    severity: Literal["nit", "suggestion", "blocker"]
    confidence: float = Field(description="0..1 confidence the comment is correct.")
    body: str = Field(description="One-paragraph review comment.")


class Review(BaseModel):
    comments: list[Comment]


class State(TypedDict):
    files: list[dict]
    review: Review | None
    posted: list[Comment]


review_llm = get_tool_model().with_structured_output(Review)


def fetch_files(state: State) -> State:
    return {"files": pr_changed_files()}


def review(state: State) -> State:
    diffs = "\n\n".join(
        f"=== {f['path']} ===\n"
        f"linter: {run_linter(f['path'])}\n"
        f"diff:\n{f['diff']}"
        for f in state["files"]
    )
    out = review_llm.invoke([
        SystemMessage(
            "You are reviewing a pull request. Produce a small list of "
            "concrete comments. Set severity to 'blocker' for security "
            "issues (e.g. plaintext passwords). Set confidence < 0.6 if "
            "you aren't sure."
        ),
        HumanMessage(diffs),
    ])
    return {"review": out}


def filter_and_post(state: State) -> State:
    keepers = [c for c in state["review"].comments if c.confidence >= CONFIDENCE_THRESHOLD]
    return {"posted": keepers}


builder = StateGraph(State)
builder.add_node("fetch", fetch_files)
builder.add_node("review", review)
builder.add_node("post", filter_and_post)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "review")
builder.add_edge("review", "post")
builder.add_edge("post", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        x = input("\nPress Enter to review the PR, q to quit: ")
        if x.lower() in {"exit", "quit", "q"}:
            break
        result = graph.invoke({"files": [], "review": None, "posted": []})
        if not result["posted"]:
            print("No high-confidence comments to post.")
            continue
        for c in result["posted"]:
            print(f"\n[{c.severity.upper()} conf={c.confidence:.2f}] {c.file}")
            print(f"  {c.body}")
