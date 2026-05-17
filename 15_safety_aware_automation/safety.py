"""15 — Safety-aware automation.

When the user says 'turn off everything', a chain of safety nodes
inspects state (oven on? garage open? security armed? pets home?
people home?) and tags each candidate device as SAFE or BLOCKED with
a reason. A final executor turns off only the SAFE ones and reports
what it skipped and why.
Run from the crash-course root:  python 15_safety_aware_automation/safety.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from applied_stubs import home_state, hass_call_service, home_action_log, reset_home_log


CANDIDATES = [
    "lights.all", "ac.living_room", "ac.bedroom", "tv.living_room",
    "blinds.south_living", "front_door_lock", "security_system",
]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    safe: list[str]
    blocked: list[tuple[str, str]]


def init_candidates(state: State) -> State:
    return {"safe": list(CANDIDATES), "blocked": []}


def block_if_cooking(state: State) -> State:
    if home_state()["oven"] == "on":
        return {"blocked": state["blocked"] + [("lights.all", "oven is on — keep kitchen lit")]}
    return {}


def block_if_garage_open(state: State) -> State:
    if home_state()["garage_door"] != "closed":
        return {"blocked": state["blocked"] + [("security_system", "garage door is open")]}
    return {}


def block_if_pets_home(state: State) -> State:
    if home_state()["pets_home"]:
        return {"blocked": state["blocked"] + [
            ("ac.living_room", "pets at home — keep climate control"),
            ("ac.bedroom",     "pets at home — keep climate control"),
        ]}
    return {}


def block_door_lock(state: State) -> State:
    # Never auto-unlock from a 'turn off everything' command.
    return {"blocked": state["blocked"] + [
        ("front_door_lock", "door locks are never auto-toggled by bulk commands"),
    ]}


def reconcile(state: State) -> State:
    blocked_names = {name for name, _ in state["blocked"]}
    remaining = [d for d in state["safe"] if d not in blocked_names]
    return {"safe": remaining}


def execute(state: State) -> State:
    for device in state["safe"]:
        hass_call_service("turn_off", entity=device)
    return {}


builder = StateGraph(State)
builder.add_node("init", init_candidates)
builder.add_node("block_cooking", block_if_cooking)
builder.add_node("block_garage", block_if_garage_open)
builder.add_node("block_pets", block_if_pets_home)
builder.add_node("block_lock", block_door_lock)
builder.add_node("reconcile", reconcile)
builder.add_node("execute", execute)

builder.add_edge(START, "init")
builder.add_edge("init", "block_cooking")
builder.add_edge("block_cooking", "block_garage")
builder.add_edge("block_garage", "block_pets")
builder.add_edge("block_pets", "block_lock")
builder.add_edge("block_lock", "reconcile")
builder.add_edge("reconcile", "execute")
builder.add_edge("execute", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        reset_home_log()
        result = graph.invoke({
            "messages": [HumanMessage(user_input)],
            "safe": [], "blocked": [],
        })
        print("\n[blocked]")
        for name, reason in result["blocked"]:
            print(f"  ✗ {name} — {reason}")
        print("\n[turned off]")
        for a in home_action_log():
            print(f"  ✓ {a.args['entity']}")
