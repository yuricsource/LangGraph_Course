"""31 — Multi-Ollama routing across machines.

Three nodes, each talking to a (potentially) different Ollama server:

  router_node      → ROUTER_URL    / ROUTER_MODEL    (fast, lightweight, e.g. a Pi)
  generator_node   → GENERATOR_URL / GENERATOR_MODEL (heavy / GPU box)
  critic_node      → CRITIC_URL    / CRITIC_MODEL    (yet another machine)

Set env vars to point each at a different IP:
  ROUTER_URL=http://192.168.1.133:11434  ROUTER_MODEL=llama3.2:3b
  GENERATOR_URL=http://192.168.1.150:11434 GENERATOR_MODEL=llama3.1:latest
  CRITIC_URL=http://192.168.1.160:11434  CRITIC_MODEL=gemma4:latest

If you have just one Ollama box, leave the defaults — every node will
hit the same server but the wiring shows where to split.
Run from the crash-course root:  python 31_multi_ollama_routing/multi_ollama.py
"""
import os
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL, OLLAMA_TOOL_MODEL, ollama_at


ROUTER_URL    = os.environ.get("ROUTER_URL",    OLLAMA_BASE_URL)
ROUTER_MODEL  = os.environ.get("ROUTER_MODEL",  OLLAMA_TOOL_MODEL)

GENERATOR_URL   = os.environ.get("GENERATOR_URL",   OLLAMA_BASE_URL)
GENERATOR_MODEL = os.environ.get("GENERATOR_MODEL", OLLAMA_CHAT_MODEL)

CRITIC_URL   = os.environ.get("CRITIC_URL",   OLLAMA_BASE_URL)
CRITIC_MODEL = os.environ.get("CRITIC_MODEL", OLLAMA_CHAT_MODEL)


class Route(BaseModel):
    target: Literal["short", "long"] = Field(
        description="short for terse Q&A, long for in-depth explanations."
    )


router_llm    = ollama_at(ROUTER_URL,    ROUTER_MODEL).with_structured_output(Route)
generator_llm = ollama_at(GENERATOR_URL, GENERATOR_MODEL)
critic_llm    = ollama_at(CRITIC_URL,    CRITIC_MODEL)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    route: str
    critique: str


def router_node(state: State) -> State:
    print(f"  [router @ {ROUTER_URL} / {ROUTER_MODEL}]", flush=True)
    d = router_llm.invoke([
        SystemMessage("Classify the user's request as 'short' (factual / one-line) "
                      "or 'long' (deep explanation)."),
        *state["messages"],
    ])
    return {"route": d.target}


def generator_node(state: State) -> State:
    print(f"  [generator @ {GENERATOR_URL} / {GENERATOR_MODEL}]", flush=True)
    style = ("Reply in ONE sentence." if state["route"] == "short"
             else "Reply with a multi-paragraph explanation.")
    resp = generator_llm.invoke([SystemMessage(style), *state["messages"]])
    return {"messages": [resp]}


def critic_node(state: State) -> State:
    print(f"  [critic    @ {CRITIC_URL} / {CRITIC_MODEL}]", flush=True)
    text = critic_llm.invoke([
        SystemMessage("One-sentence review: is the previous reply correct and on-topic? "
                      "Reply 'OK: <comment>' or 'NOT-OK: <comment>'."),
        *state["messages"],
    ]).content
    return {"critique": text}


builder = StateGraph(State)
builder.add_node("router", router_node)
builder.add_node("generator", generator_node)
builder.add_node("critic", critic_node)
builder.add_edge(START, "router")
builder.add_edge("router", "generator")
builder.add_edge("generator", "critic")
builder.add_edge("critic", END)

graph = builder.compile()


if __name__ == "__main__":
    print(f"Router    → {ROUTER_URL}    ({ROUTER_MODEL})")
    print(f"Generator → {GENERATOR_URL} ({GENERATOR_MODEL})")
    print(f"Critic    → {CRITIC_URL}    ({CRITIC_MODEL})")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        result = graph.invoke({"messages": [HumanMessage(user_input)],
                               "route": "", "critique": ""})
        print(f"\n[{result['route']}]")
        print(f"Reply: {result['messages'][-1].content}")
        print(f"Critic: {result['critique']}")
