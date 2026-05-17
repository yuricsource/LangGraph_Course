"""22 — Email/calendar triage with HITL.

For each email in the inbox: classify urgency, draft a reply, then
pause via interrupt() for the human to approve/edit/skip the send.
This is the canonical 'classify → draft → approve → act' pipeline.
Run from the crash-course root:  python 22_email_triage/triage.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model
from applied_stubs import inbox, send_email, sent_emails, reset_sent_emails


class State(TypedDict):
    queue: list[dict]
    current: dict | None
    urgency: str
    draft: str
    actions: list[str]


class Triage(BaseModel):
    urgency: Literal["high", "medium", "low"]
    needs_reply: bool = Field(description="Whether a reply is required at all.")


triage_llm = get_tool_model().with_structured_output(Triage)
draft_llm = get_chat_model()


def load_inbox(state: State) -> State:
    return {"queue": inbox(), "actions": []}


def take_next(state: State) -> State:
    if not state["queue"]:
        return {"current": None}
    head, *rest = state["queue"]
    return {"current": head, "queue": rest}


def classify(state: State) -> State:
    triage = triage_llm.invoke([
        SystemMessage("Classify the urgency of an email. high/medium/low. "
                      "Newsletters are low and need_reply=False."),
        HumanMessage(str(state["current"])),
    ])
    return {"urgency": triage.urgency,
            "draft": "(skip — no reply needed)" if not triage.needs_reply else ""}


def draft_reply(state: State) -> State:
    if state["draft"].startswith("(skip"):
        return {}
    text = draft_llm.invoke([
        SystemMessage("Draft a short, professional reply. Output only the reply body."),
        HumanMessage(f"Email: {state['current']}"),
    ]).content
    return {"draft": text}


def approve(state: State) -> State:
    if state["draft"].startswith("(skip"):
        return {"actions": state["actions"] + [f"skipped {state['current']['id']}"]}
    decision = interrupt({
        "from": state["current"]["from"],
        "subject": state["current"]["subject"],
        "urgency": state["urgency"],
        "draft": state["draft"],
    })
    if decision == "yes":
        send_email(state["current"]["from"],
                   f"Re: {state['current']['subject']}", state["draft"])
        return {"actions": state["actions"] + [f"sent {state['current']['id']}"]}
    return {"actions": state["actions"] + [f"declined {state['current']['id']}"]}


def more(state: State) -> Literal["take_next", "__end__"]:
    return "take_next" if state["queue"] else END


builder = StateGraph(State)
builder.add_node("load", load_inbox)
builder.add_node("take_next", take_next)
builder.add_node("classify", classify)
builder.add_node("draft", draft_reply)
builder.add_node("approve", approve)
builder.add_edge(START, "load")
builder.add_edge("load", "take_next")
builder.add_edge("take_next", "classify")
builder.add_edge("classify", "draft")
builder.add_edge("draft", "approve")
builder.add_conditional_edges("approve", more, {"take_next": "take_next", END: END})

graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": str(uuid4())}}
    reset_sent_emails()
    state = {"queue": [], "current": None, "urgency": "", "draft": "", "actions": []}
    result = graph.invoke(state, config=cfg)
    while True:
        interrupts = result.get("__interrupt__")
        if not interrupts:
            break
        payload = interrupts[0].value
        print(f"\nFrom: {payload['from']}\nSubject: {payload['subject']}\nUrgency: {payload['urgency']}")
        print(f"--- draft ---\n{payload['draft']}\n-------------")
        ans = input("Send? [y/N/q]: ").strip().lower()
        if ans == "q":
            break
        decision = "yes" if ans in {"y", "yes"} else "no"
        result = graph.invoke(Command(resume=decision), config=cfg)

    print("\n[actions]")
    for a in result.get("actions", []):
        print(f"  - {a}")
    print(f"[sent {len(sent_emails())} emails]")
