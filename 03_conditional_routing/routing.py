"""03 — Conditional routing.

A router node looks at the user's message, picks a category
('math' / 'translate' / 'chat'), and `add_conditional_edges` sends
control to one of three specialist nodes. Each specialist answers
with its own system prompt.
Run from the crash-course root:  python 03_conditional_routing/routing.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from config import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    route: str


llm = get_chat_model()

ROUTER_PROMPT = SystemMessage(
    "Classify the user message into exactly one word: "
    "'math' if it's an arithmetic or numeric problem, "
    "'translate' if it asks to translate text into another language, "
    "'chat' for anything else. Reply with just the single word."
)


def router(state: State) -> State:
    last = state["messages"][-1]
    reply = llm.invoke([ROUTER_PROMPT, last]).content.strip().lower()
    route = reply if reply in {"math", "translate", "chat"} else "chat"
    return {"route": route}


def math_node(state: State) -> State:
    sys_msg = SystemMessage("You are a careful math tutor. Show your work step by step.")
    resp = llm.invoke([sys_msg] + state["messages"])
    return {"messages": [resp]}


def translate_node(state: State) -> State:
    sys_msg = SystemMessage("You are a precise translator. Translate exactly, no commentary.")
    resp = llm.invoke([sys_msg] + state["messages"])
    return {"messages": [resp]}


def chat_node(state: State) -> State:
    sys_msg = SystemMessage("You are a friendly conversationalist. Keep replies short.")
    resp = llm.invoke([sys_msg] + state["messages"])
    return {"messages": [resp]}


def pick_next(state: State) -> Literal["math", "translate", "chat"]:
    return state["route"]


builder = StateGraph(State)
builder.add_node("router", router)
builder.add_node("math", math_node)
builder.add_node("translate", translate_node)
builder.add_node("chat", chat_node)

builder.add_edge(START, "router")
builder.add_conditional_edges("router", pick_next, {
    "math": "math",
    "translate": "translate",
    "chat": "chat",
})
builder.add_edge("math", END)
builder.add_edge("translate", END)
builder.add_edge("chat", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = graph.invoke({"messages": [HumanMessage(content=user_input)], "route": ""})
        print(f"\n[routed to: {result['route']}]")
        print("Bot:", result["messages"][-1].content)
