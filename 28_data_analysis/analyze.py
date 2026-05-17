"""28 — Data analysis pipeline with export approval.

load → clean → analyze (LLM) → detect_anomalies (deterministic) →
report (LLM) → human approves export.
Run from the crash-course root:  python 28_data_analysis/analyze.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

from config import get_chat_model
from applied_stubs import load_dataset, export_report


class State(TypedDict):
    rows: list[dict]
    summary_stats: dict
    anomalies: list[dict]
    report: str
    exported: bool


llm = get_chat_model()


def load(state: State) -> State:
    return {"rows": load_dataset("orders")}


def clean(state: State) -> State:
    rows = [r for r in state["rows"] if r["orders"] is not None]
    return {"rows": rows}


def analyze(state: State) -> State:
    orders = [r["orders"] for r in state["rows"]]
    avg = sum(orders) / len(orders) if orders else 0
    return {"summary_stats": {"n": len(orders), "avg_orders": avg,
                              "min": min(orders), "max": max(orders)}}


def detect_anomalies(state: State) -> State:
    avg = state["summary_stats"]["avg_orders"]
    flagged = [r for r in state["rows"] if r["orders"] < avg * 0.4]
    return {"anomalies": flagged}


def write_report(state: State) -> State:
    ctx = f"Stats: {state['summary_stats']}\nAnomalies: {state['anomalies']}"
    text = llm.invoke([
        SystemMessage("Write a 4-sentence executive summary for the data team."),
        HumanMessage(ctx),
    ]).content
    return {"report": text}


def approve_and_export(state: State) -> State:
    decision = interrupt({
        "stats": state["summary_stats"],
        "anomalies": state["anomalies"],
        "report": state["report"],
    })
    if decision != "yes":
        return {"exported": False}
    export_report("orders-weekly", state["report"])
    return {"exported": True}


builder = StateGraph(State)
builder.add_node("load", load)
builder.add_node("clean", clean)
builder.add_node("analyze", analyze)
builder.add_node("anomalies", detect_anomalies)
builder.add_node("report", write_report)
builder.add_node("approve_and_export", approve_and_export)
builder.add_edge(START, "load")
builder.add_edge("load", "clean")
builder.add_edge("clean", "analyze")
builder.add_edge("analyze", "anomalies")
builder.add_edge("anomalies", "report")
builder.add_edge("report", "approve_and_export")
builder.add_edge("approve_and_export", END)

graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    while True:
        x = input("\nPress Enter to run the pipeline, q to quit: ")
        if x.lower() in {"exit", "quit", "q"}:
            break
        cfg = {"configurable": {"thread_id": str(uuid4())}}
        first = graph.invoke({
            "rows": [], "summary_stats": {}, "anomalies": [],
            "report": "", "exported": False,
        }, config=cfg)
        ints = first.get("__interrupt__")
        if ints:
            ev = ints[0].value
            print(f"\nStats: {ev['stats']}")
            print(f"Anomalies: {ev['anomalies']}")
            print(f"\nReport:\n{ev['report']}")
            ans = input("\nExport? [y/N]: ").strip().lower()
            d = "yes" if ans in {"y", "yes"} else "no"
            final = graph.invoke(Command(resume=d), config=cfg)
            print(f"\nexported: {final['exported']}")
