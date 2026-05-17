"""05 — Memory via MemorySaver checkpointer.

Same one-node graph as example 01, but with a `MemorySaver`
checkpointer attached. Each invocation passes a `thread_id`; the
graph reloads the previous state for that thread before running and
saves the new state afterwards. The bot now remembers your name,
previous topics, etc.

Try running, telling it your name, exiting (q), restarting, and
asking 'what's my name?'. It will NOT remember — MemorySaver lives
in-process. Use SqliteSaver / PostgresSaver for durable memory.
Run from the crash-course root:  python 05_memory_checkpointer/memory.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from config import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = get_chat_model()


def chatbot(state: State) -> State:
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    thread_id = str(uuid4())
    print(f"[thread_id: {thread_id}]")
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print("\nBot:", result["messages"][-1].content)
