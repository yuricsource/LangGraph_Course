"""21 — Personal assistant with persistent memory.

Chat agent with MemorySaver checkpointer + tools for calendar and
inbox. Across turns it remembers preferences ('I prefer morning
meetings'), pending tasks, and previous decisions.
Run from the crash-course root:  python 21_personal_assistant_memory/assistant.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from config import get_tool_model
from applied_stubs import calendar_today, inbox


@tool
def show_calendar() -> list[dict]:
    """Return today's calendar events."""
    return calendar_today()


@tool
def show_inbox() -> list[dict]:
    """Return current unread emails (id, from, subject, body)."""
    return inbox()


agent = create_react_agent(
    get_tool_model(),
    tools=[show_calendar, show_inbox],
    checkpointer=MemorySaver(),
    prompt=SystemMessage(
        "You are a personal assistant. You have access to the user's "
        "calendar and inbox via tools. Remember preferences and pending "
        "decisions across turns. Keep replies short."
    ),
)


if __name__ == "__main__":
    thread_id = str(uuid4())
    print(f"[thread_id: {thread_id}]")
    cfg = {"configurable": {"thread_id": thread_id}}
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=cfg,
        )
        # Last AI message that has content (not tool call) is the reply.
        for m in reversed(result["messages"]):
            if m.__class__.__name__ == "AIMessage" and m.content and not getattr(m, "tool_calls", None):
                print(f"\nAssistant: {m.content}")
                break
