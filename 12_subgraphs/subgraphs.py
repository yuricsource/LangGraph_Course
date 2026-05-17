"""12 — Subgraphs.

A parent graph treats a compiled child graph as a single node. The
child has its own private state schema. Where the parent and child
schemas share field names (here: `text`), state flows through
automatically; child-only fields stay inside the child.

Parent flow:  fetch → SUMMARIZE_SUBGRAPH → publish
Child flow:   clean → condense → format
Run from the crash-course root:  python 12_subgraphs/subgraphs.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

from config import get_chat_model


llm = get_chat_model()


# ---------- Child subgraph: 'summarize' --------------------------------

class SummarizeState(TypedDict):
    text: str          # input
    cleaned: str       # internal
    summary: str       # output


def clean(state: SummarizeState) -> SummarizeState:
    # Strip leading/trailing whitespace and collapse blank lines.
    cleaned = "\n".join(line for line in state["text"].splitlines() if line.strip())
    return {"cleaned": cleaned}


def condense(state: SummarizeState) -> SummarizeState:
    summary = llm.invoke([
        SystemMessage("Summarize the following in 2 sentences. No preamble."),
        HumanMessage(state["cleaned"]),
    ]).content
    return {"summary": summary}


def format_summary(state: SummarizeState) -> SummarizeState:
    return {"summary": f"TL;DR — {state['summary'].strip()}"}


sub_builder = StateGraph(SummarizeState)
sub_builder.add_node("clean", clean)
sub_builder.add_node("condense", condense)
sub_builder.add_node("format", format_summary)
sub_builder.add_edge(START, "clean")
sub_builder.add_edge("clean", "condense")
sub_builder.add_edge("condense", "format")
sub_builder.add_edge("format", END)
summarize_subgraph = sub_builder.compile()


# ---------- Parent graph -----------------------------------------------

class ParentState(TypedDict):
    topic: str
    text: str          # produced by `fetch`, consumed by the subgraph
    summary: str       # produced by the subgraph, consumed by `publish`
    published: str


def fetch(state: ParentState) -> ParentState:
    """Simulate fetching some content about a topic."""
    article = llm.invoke([
        SystemMessage(
            "Write a 120-word informative paragraph about the topic. "
            "Plain prose, no headings."
        ),
        HumanMessage(state["topic"]),
    ]).content
    return {"text": article}


def publish(state: ParentState) -> ParentState:
    return {"published": f"=== {state['topic']} ===\n{state['summary']}"}


builder = StateGraph(ParentState)
builder.add_node("fetch", fetch)
# Pass the compiled subgraph directly as a node — LangGraph maps the
# parent's `text` into the child's input and the child's `summary`
# back into the parent.
builder.add_node("summarize", summarize_subgraph)
builder.add_node("publish", publish)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "summarize")
builder.add_edge("summarize", "publish")
builder.add_edge("publish", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nTopic: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = graph.invoke({
            "topic": user_input,
            "text": "",
            "summary": "",
            "published": "",
        })
        print("\n[full article]")
        print(result["text"])
        print("\n[from subgraph]")
        print(result["summary"])
        print("\n[published]")
        print(result["published"])
