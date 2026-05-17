"""02 — Streaming chatbot.

Identical graph to example 01, but uses `graph.stream(..., stream_mode='messages')`
so the LLM's tokens print as soon as they arrive instead of after the
whole response is generated.
Run from the crash-course root:  python 02_streaming_chatbot/chatbot.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from config import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = get_chat_model()


def chatbot(state: State) -> State:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        print("\nBot: ", end="", flush=True)
        # stream_mode='messages' yields (message_chunk, metadata) tuples
        # for each token produced by an LLM node anywhere in the graph.
        for chunk, _meta in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            stream_mode="messages",
        ):
            print(chunk.content, end="", flush=True)
        print()
