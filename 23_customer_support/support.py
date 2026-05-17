"""23 — Customer support triage.

Pulls a ticket, looks up the customer's account, searches the KB,
proposes a fix. If the LLM's confidence is below a threshold, the
ticket is escalated to a human CSM instead of auto-replying.
Run from the crash-course root:  python 23_customer_support/support.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model
from applied_stubs import get_ticket, account_info, kb_search


class State(TypedDict):
    ticket_id: str
    ticket: dict
    account: dict
    kb_hits: list[dict]
    proposal: str
    confidence: float
    decision: str


class FixProposal(BaseModel):
    proposal: str = Field(description="Reply to send to the customer.")
    confidence: float = Field(description="0..1 confidence that this fixes their issue.")


fix_llm = get_tool_model().with_structured_output(FixProposal)


def fetch_ticket(state: State) -> State:
    return {"ticket": get_ticket(state["ticket_id"])}


def lookup_account(state: State) -> State:
    return {"account": account_info(state["ticket"]["customer"])}


def search_kb(state: State) -> State:
    return {"kb_hits": kb_search(state["ticket"]["subject"])}


def propose(state: State) -> State:
    ctx = (
        f"Ticket: {state['ticket']}\n"
        f"Account: {state['account']}\n"
        f"KB hits: {state['kb_hits']}\n"
    )
    result = fix_llm.invoke([
        SystemMessage(
            "Draft a helpful reply citing KB articles where they apply. "
            "Set confidence in 0..1. If the issue is unclear or you "
            "lack data, set confidence < 0.5."
        ),
        HumanMessage(ctx),
    ])
    return {"proposal": result.proposal, "confidence": result.confidence}


def route(state: State) -> Literal["reply", "escalate"]:
    return "reply" if state["confidence"] >= 0.7 else "escalate"


def reply(state: State) -> State:
    return {"decision": f"AUTO REPLY (conf={state['confidence']:.2f}):\n{state['proposal']}"}


def escalate(state: State) -> State:
    return {"decision": (
        f"ESCALATED to {state['account']['csm']} (conf={state['confidence']:.2f}). "
        f"Draft for context:\n{state['proposal']}"
    )}


builder = StateGraph(State)
builder.add_node("fetch", fetch_ticket)
builder.add_node("account", lookup_account)
builder.add_node("kb", search_kb)
builder.add_node("propose", propose)
builder.add_node("reply", reply)
builder.add_node("escalate", escalate)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "account")
builder.add_edge("account", "kb")
builder.add_edge("kb", "propose")
builder.add_conditional_edges("propose", route, {"reply": "reply", "escalate": "escalate"})
builder.add_edge("reply", END)
builder.add_edge("escalate", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        tid = input("\nTicket id (any string, q to quit): ")
        if tid.lower() in {"exit", "quit", "q"}:
            break
        result = graph.invoke({
            "ticket_id": tid, "ticket": {}, "account": {}, "kb_hits": [],
            "proposal": "", "confidence": 0.0, "decision": "",
        })
        print(f"\n{result['decision']}")
