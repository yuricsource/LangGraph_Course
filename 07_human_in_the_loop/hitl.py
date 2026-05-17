"""07 — Human-in-the-loop with interrupt().

The graph proposes a 'sensitive' action (here: 'sending an email'),
then pauses with `interrupt()` to ask the human for approval. The
main loop catches the interrupt, asks y/n, and resumes the graph
with `Command(resume=...)`.

Requires a checkpointer — interrupts work by persisting the paused
state, then re-entering it via the same `thread_id`.
Run from the crash-course root:  python 07_human_in_the_loop/hitl.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from config import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    draft: str
    sent: bool


llm = get_chat_model()


def compose(state: State) -> State:
    """LLM drafts an email based on the user's request."""
    sys_msg = SystemMessage(
        "Draft a short professional email based on the user's request. "
        "Reply with ONLY the email body — no commentary."
    )
    draft = llm.invoke([sys_msg] + state["messages"]).content
    return {"draft": draft}


def approve_and_send(state: State) -> State:
    """Pause for human approval, then 'send' the email."""
    decision = interrupt({
        "question": "Send this email?",
        "draft": state["draft"],
    })
    if decision == "yes":
        # In a real app, you would actually send it here.
        return {"sent": True, "messages": [
            SystemMessage(f"Email sent:\n{state['draft']}")
        ]}
    return {"sent": False, "messages": [
        SystemMessage("Email NOT sent (rejected by human).")
    ]}


builder = StateGraph(State)
builder.add_node("compose", compose)
builder.add_node("approve_and_send", approve_and_send)
builder.add_edge(START, "compose")
builder.add_edge("compose", "approve_and_send")
builder.add_edge("approve_and_send", END)

graph = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    while True:
        user_input = input("\nWhat email do you want drafted? ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        thread = {"configurable": {"thread_id": str(uuid4())}}

        # First invocation runs until the interrupt() and stops.
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)], "draft": "", "sent": False},
            config=thread,
        )

        # When interrupted, the result has an '__interrupt__' key with the payload.
        interrupts = result.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value
            print("\n--- Draft ---")
            print(payload["draft"])
            print("-------------")
            decision = input("Send it? [y/N]: ").strip().lower()
            decision = "yes" if decision in {"y", "yes"} else "no"

            # Resume by passing Command(resume=...) on the same thread_id.
            final = graph.invoke(Command(resume=decision), config=thread)
            print("\n", final["messages"][-1].content)
