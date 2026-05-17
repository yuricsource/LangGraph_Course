"""20 — Security incident classification.

A motion event arrives. The agent: gathers evidence (camera, known
phones home, time of day), then uses structured output to classify
the event as 'false_alarm' / 'suspicious' / 'verified_intrusion',
then branches to a graded response.
Run from the crash-course root:  python 20_security_incident/incident.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from datetime import datetime
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model
from applied_stubs import (
    motion_event, camera_snapshot, known_phones_home,
    hass_call_service, home_action_log, reset_home_log, send_email,
)


class State(TypedDict):
    zone: str
    evidence: dict
    severity: str
    notes: str


class Classification(BaseModel):
    severity: Literal["false_alarm", "suspicious", "verified_intrusion"]
    notes: str = Field(description="One-sentence rationale.")


llm = get_tool_model().with_structured_output(Classification)


def gather_evidence(state: State) -> State:
    evt = motion_event(state["zone"], datetime.now().isoformat())
    cam = camera_snapshot(state["zone"])
    return {"evidence": {
        "event": evt,
        "camera": cam,
        "residents_home": known_phones_home(),
        "hour": datetime.now().hour,
    }}


def classify(state: State) -> State:
    result = llm.invoke([
        SystemMessage(
            "Classify a home security event. "
            "false_alarm: residents home AND no person on camera. "
            "suspicious: late night and a person on camera but no residents flagged. "
            "verified_intrusion: clear person on camera, no residents home, unusual hour."
        ),
        HumanMessage(str(state["evidence"])),
    ])
    return {"severity": result.severity, "notes": result.notes}


def low_response(state: State) -> State:
    return {}   # do nothing


def medium_response(state: State) -> State:
    hass_call_service("light.turn_on", entity="light.entry", brightness=255)
    return {}


def high_response(state: State) -> State:
    hass_call_service("light.turn_on", entity="light.all", brightness=255)
    hass_call_service("siren.activate", entity="siren.outdoor")
    send_email("owner@home.com",
               f"Security alert: {state['zone']}",
               f"Severity={state['severity']}. {state['notes']}")
    return {}


def pick_response(state: State) -> Literal["low", "medium", "high"]:
    return {"false_alarm": "low", "suspicious": "medium",
            "verified_intrusion": "high"}[state["severity"]]


builder = StateGraph(State)
builder.add_node("gather", gather_evidence)
builder.add_node("classify", classify)
builder.add_node("low", low_response)
builder.add_node("medium", medium_response)
builder.add_node("high", high_response)
builder.add_edge(START, "gather")
builder.add_edge("gather", "classify")
builder.add_conditional_edges("classify", pick_response,
                              {"low": "low", "medium": "medium", "high": "high"})
builder.add_edge("low", END)
builder.add_edge("medium", END)
builder.add_edge("high", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        zone = input("\nMotion in which zone? (front_door / driveway / back_yard, q to quit): ")
        if zone.lower() in {"exit", "quit", "q"}:
            break
        reset_home_log()
        result = graph.invoke({"zone": zone, "evidence": {}, "severity": "", "notes": ""})
        print(f"\n[severity: {result['severity']}]  {result['notes']}")
        for a in home_action_log():
            print(f"  - {a.name} {a.args}")
