"""16 — Human approval before unlocking the door.

Goal: 'Unlock the front door for the cleaner'. The graph runs
deterministic verification checks (calendar window, person on camera,
known phone home), summarises the evidence, and then asks the human
to approve via interrupt(). The lock service is only called on yes.
Run from the crash-course root:  python 16_human_approval_unlock/unlock.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from datetime import datetime
from typing import TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

from applied_stubs import (
    calendar_today, camera_snapshot, known_phones_home,
    hass_call_service, home_action_log, reset_home_log,
)


class State(TypedDict):
    request: str
    in_window: bool
    person_on_camera: bool
    resident_home: bool
    unlocked: bool


def check_calendar(state: State) -> State:
    now = datetime.now().isoformat()
    events = [e for e in calendar_today() if "cleaner" in e["title"].lower()]
    in_window = any(e["start"] <= now <= e["end"] for e in events)
    return {"in_window": in_window}


def check_camera(state: State) -> State:
    snap = camera_snapshot("front_door")
    return {"person_on_camera": snap["persons"] >= 1 and snap["confidence"] > 0.5}


def check_residents(state: State) -> State:
    return {"resident_home": bool(known_phones_home())}


def approve_and_unlock(state: State) -> State:
    decision = interrupt({
        "question": "Unlock the front door?",
        "evidence": {
            "in_scheduled_window": state["in_window"],
            "person_at_door": state["person_on_camera"],
            "resident_home": state["resident_home"],
        },
    })
    if decision == "yes":
        hass_call_service("lock.unlock", entity="lock.front_door")
        return {"unlocked": True}
    return {"unlocked": False}


builder = StateGraph(State)
builder.add_node("check_calendar", check_calendar)
builder.add_node("check_camera", check_camera)
builder.add_node("check_residents", check_residents)
builder.add_node("approve_and_unlock", approve_and_unlock)
builder.add_edge(START, "check_calendar")
builder.add_edge("check_calendar", "check_camera")
builder.add_edge("check_camera", "check_residents")
builder.add_edge("check_residents", "approve_and_unlock")
builder.add_edge("approve_and_unlock", END)

graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    while True:
        user_input = input("\nRequest: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        reset_home_log()
        cfg = {"configurable": {"thread_id": str(uuid4())}}
        first = graph.invoke(
            {"request": user_input, "in_window": False,
             "person_on_camera": False, "resident_home": False, "unlocked": False},
            config=cfg,
        )
        interrupts = first.get("__interrupt__")
        if interrupts:
            ev = interrupts[0].value
            print("\n[evidence]")
            for k, v in ev["evidence"].items():
                print(f"  {'✓' if v else '✗'} {k}")
            ans = input("Unlock? [y/N]: ").strip().lower()
            decision = "yes" if ans in {"y", "yes"} else "no"
            final = graph.invoke(Command(resume=decision), config=cfg)
            print(f"\nUnlocked: {final['unlocked']}")
            for a in home_action_log():
                print(f"  [executed] {a.name} {a.args}")
