"""25 — IoT sensor anomaly → maintenance workflow.

For each sensor: read its recent readings, compare against thresholds,
classify the trend with structured output, and open a maintenance
ticket if needed.
Run from the crash-course root:  python 25_iot_monitoring/iot.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model
from applied_stubs import sensor_readings, sensor_thresholds, open_maintenance_ticket


class State(TypedDict):
    sensor_id: str
    readings: list[float]
    thresholds: dict
    status: str
    note: str
    ticket: str


class Diagnosis(BaseModel):
    status: Literal["normal", "warning", "critical"]
    note: str = Field(description="One-sentence summary of the trend.")


diag_llm = get_tool_model().with_structured_output(Diagnosis)


def read(state: State) -> State:
    return {
        "readings": sensor_readings(state["sensor_id"]),
        "thresholds": sensor_thresholds(state["sensor_id"]),
    }


def diagnose(state: State) -> State:
    over = [r for r in state["readings"] if r > state["thresholds"].get("max", 1e9)]
    ctx = (
        f"Sensor {state['sensor_id']}\n"
        f"Readings (chronological): {state['readings']}\n"
        f"Thresholds: {state['thresholds']}\n"
        f"Values over max: {over}"
    )
    d = diag_llm.invoke([
        SystemMessage("Classify the sensor trend as normal/warning/critical."),
        HumanMessage(ctx),
    ])
    return {"status": d.status, "note": d.note}


def maybe_ticket(state: State) -> State:
    if state["status"] == "critical":
        ticket = open_maintenance_ticket(state["sensor_id"], state["note"])
        return {"ticket": ticket}
    return {"ticket": ""}


builder = StateGraph(State)
builder.add_node("read", read)
builder.add_node("diagnose", diagnose)
builder.add_node("maybe_ticket", maybe_ticket)
builder.add_edge(START, "read")
builder.add_edge("read", "diagnose")
builder.add_edge("diagnose", "maybe_ticket")
builder.add_edge("maybe_ticket", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        sid = input("\nSensor id (try 'press_03' for anomaly, q to quit): ")
        if sid.lower() in {"exit", "quit", "q"}:
            break
        result = graph.invoke({
            "sensor_id": sid, "readings": [], "thresholds": {},
            "status": "", "note": "", "ticket": "",
        })
        print(f"\nStatus: {result['status']}\nNote: {result['note']}")
        if result["ticket"]:
            print(f"Ticket: {result['ticket']}")
