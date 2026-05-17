"""24 — DevOps runbook automation.

An alert fires. The agent gathers metrics + logs, diagnoses the
issue, proposes a remediation, then pauses via interrupt() for the
on-call human to approve before any destructive action (restart,
scale, deploy) happens.
Run from the crash-course root:  python 24_devops_runbook/runbook.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from config import get_tool_model
from applied_stubs import system_metrics, fetch_logs


class State(TypedDict):
    alert: str
    metrics: dict
    api_logs: list[str]
    db_logs: list[str]
    diagnosis: str
    remediation: str
    executed: bool


class Plan(BaseModel):
    diagnosis: str = Field(description="One-sentence root cause.")
    remediation: str = Field(description="Concrete action, e.g. 'restart api service'.")


plan_llm = get_tool_model().with_structured_output(Plan)


def gather(state: State) -> State:
    return {
        "metrics": system_metrics(),
        "api_logs": fetch_logs("api", lines=10),
        "db_logs": fetch_logs("db", lines=10),
    }


def diagnose(state: State) -> State:
    ctx = (
        f"Alert: {state['alert']}\n"
        f"Metrics: {state['metrics']}\n"
        f"API logs: {state['api_logs']}\n"
        f"DB logs: {state['db_logs']}"
    )
    plan = plan_llm.invoke([
        SystemMessage("You are an SRE assistant. Diagnose the issue and propose ONE concrete remediation."),
        HumanMessage(ctx),
    ])
    return {"diagnosis": plan.diagnosis, "remediation": plan.remediation}


def approve_and_act(state: State) -> State:
    decision = interrupt({
        "diagnosis": state["diagnosis"],
        "remediation": state["remediation"],
    })
    if decision != "yes":
        return {"executed": False}
    # In real life: ssh, run the playbook, etc.
    return {"executed": True}


builder = StateGraph(State)
builder.add_node("gather", gather)
builder.add_node("diagnose", diagnose)
builder.add_node("approve_and_act", approve_and_act)
builder.add_edge(START, "gather")
builder.add_edge("gather", "diagnose")
builder.add_edge("diagnose", "approve_and_act")
builder.add_edge("approve_and_act", END)

graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    while True:
        alert = input("\nAlert text (q to quit): ")
        if alert.lower() in {"exit", "quit", "q"}:
            break
        cfg = {"configurable": {"thread_id": str(uuid4())}}
        first = graph.invoke({
            "alert": alert, "metrics": {}, "api_logs": [], "db_logs": [],
            "diagnosis": "", "remediation": "", "executed": False,
        }, config=cfg)
        ints = first.get("__interrupt__")
        if ints:
            ev = ints[0].value
            print(f"\nDiagnosis: {ev['diagnosis']}\nRemediation: {ev['remediation']}")
            ans = input("Apply? [y/N]: ").strip().lower()
            d = "yes" if ans in {"y", "yes"} else "no"
            final = graph.invoke(Command(resume=d), config=cfg)
            print(f"\nexecuted: {final['executed']}")
