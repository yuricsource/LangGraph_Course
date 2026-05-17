"""01 — Basic chatbot.

The smallest useful LangGraph: one node that calls the LLM, with a
`messages` state that auto-appends new turns thanks to `add_messages`.
Run from the crash-course root:  python 01_basic_chatbot/chatbot.py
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

        result = graph.invoke({"messages": [HumanMessage(content=user_input)]})
        print("\nBot:", result["messages"][-1].content)
