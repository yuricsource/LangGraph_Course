"""14 — Home Assistant + Node-RED supervisor.

A supervisor LLM routes the user's request between two specialist
sub-agents:
  - 'hass_agent' — calls Home Assistant services directly
  - 'noderef_agent' — triggers existing Node-RED flow webhooks

Then a HITL approval gate confirms destructive actions before any
service call actually fires.
Run from the crash-course root:  python 14_home_assistant_supervisor/ha_supervisor.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model
from applied_stubs import home_state, hass_call_service, home_action_log, reset_home_log


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    route: str
    proposed_action: str


class Route(BaseModel):
    target: Literal["hass", "nodered"] = Field(
        description="hass = call a Home Assistant service directly; "
                    "nodered = trigger an existing Node-RED automation flow."
    )


supervisor_llm = get_tool_model().with_structured_output(Route)
worker_llm = get_chat_model()


def supervisor(state: State) -> State:
    decision = supervisor_llm.invoke([
        SystemMessage(
            "You route home automation requests between two backends:\n"
            "- hass: direct device control (lights, AC, blinds, locks)\n"
            "- nodered: complex flows already wired up (movie_mode, bedtime, "
            "guest_arrived, vacation_mode)\n"
            "Pick 'nodered' when the user names a named scene/routine; "
            "otherwise pick 'hass'."
        ),
        *state["messages"],
    ])
    return {"route": decision.target}


def hass_agent(state: State) -> State:
    state_snapshot = home_state()
    plan = worker_llm.invoke([
        SystemMessage(
            f"You propose a single Home Assistant service call for the user's request.\n"
            f"Current home state: {state_snapshot}\n"
            f"Reply with one line: <service> <entity> [args]. Example: "
            f"'light.turn_on light.kitchen brightness=200'."
        ),
        *state["messages"],
    ]).content.strip()
    return {"proposed_action": f"hass: {plan}"}


def nodered_agent(state: State) -> State:
    flow = worker_llm.invoke([
        SystemMessage(
            "You map the user's request to the name of an existing Node-RED flow. "
            "Reply with just the flow name (movie_mode, bedtime, guest_arrived, vacation_mode)."
        ),
        *state["messages"],
    ]).content.strip().lower()
    return {"proposed_action": f"nodered: {flow}"}


def approval_gate(state: State) -> State:
    decision = interrupt({
        "question": "Execute this action?",
        "action": state["proposed_action"],
    })
    if decision != "yes":
        return {"messages": [SystemMessage("Cancelled by user.")]}
    if state["proposed_action"].startswith("hass: "):
        service_line = state["proposed_action"][len("hass: "):]
        result = hass_call_service("execute", service_line=service_line)
    else:
        flow = state["proposed_action"][len("nodered: "):]
        result = hass_call_service("webhook.nodered", flow=flow)
    return {"messages": [SystemMessage(f"Done: {result}")]}


def pick_worker(state: State) -> Literal["hass_agent", "nodered_agent"]:
    return "hass_agent" if state["route"] == "hass" else "nodered_agent"


builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("hass_agent", hass_agent)
builder.add_node("nodered_agent", nodered_agent)
builder.add_node("approval", approval_gate)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", pick_worker,
                              {"hass_agent": "hass_agent", "nodered_agent": "nodered_agent"})
builder.add_edge("hass_agent", "approval")
builder.add_edge("nodered_agent", "approval")
builder.add_edge("approval", END)

graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    from uuid import uuid4
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        reset_home_log()
        cfg = {"configurable": {"thread_id": str(uuid4())}}
        first = graph.invoke(
            {"messages": [HumanMessage(user_input)], "route": "", "proposed_action": ""},
            config=cfg,
        )
        interrupts = first.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value
            print(f"\nProposed: {payload['action']}")
            ans = input("Approve? [y/N]: ").strip().lower()
            decision = "yes" if ans in {"y", "yes"} else "no"
            final = graph.invoke(Command(resume=decision), config=cfg)
            print(final["messages"][-1].content)
            for a in home_action_log():
                print(f"  [executed] {a.name} {a.args}")
