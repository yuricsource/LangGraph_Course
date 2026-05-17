"""08 — Multi-agent supervisor.

A 'supervisor' LLM looks at the conversation so far and decides which
specialist agent should act next: 'researcher' (generates facts) or
'writer' (formats them into a polished answer). When the supervisor
emits 'FINISH', the graph returns.

The supervisor uses structured output (Literal route) to keep its
decisions parseable. Workers are just plain LLM nodes with their own
system prompts.
Run from the crash-course root:  python 08_multi_agent_supervisor/supervisor.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next: str
    turns: int


WORKERS = ["researcher", "writer"]
MAX_TURNS = 3   # hard cap — small LLMs sometimes forget to emit FINISH


class Route(BaseModel):
    """Which worker should act next, or FINISH when the answer is ready."""

    next: Literal["researcher", "writer", "FINISH"] = Field(
        description="The next agent to call, or FINISH if the answer is complete."
    )


supervisor_llm = get_tool_model().with_structured_output(Route)
worker_llm = get_chat_model()


SUPERVISOR_PROMPT = (
    "You are a supervisor coordinating two workers:\n"
    "- researcher: gathers a short bulleted list of facts.\n"
    "- writer: turns facts (or the question) into a polished prose answer.\n"
    "\n"
    "Routing rules (apply in order, pick the FIRST one that matches):\n"
    "1. If the writer has ALREADY produced a polished answer to the user's "
    "question in the conversation, respond with FINISH. Do not call writer twice.\n"
    "2. If no facts have been gathered yet and the question benefits from "
    "research, respond with researcher.\n"
    "3. Otherwise respond with writer.\n"
    "\n"
    "Look at the LAST message in the conversation. If it is a polished prose "
    "answer from the writer, you MUST respond with FINISH."
)


def supervisor(state: State) -> State:
    if state["turns"] >= MAX_TURNS:
        return {"next": "FINISH", "turns": state["turns"] + 1}
    decision = supervisor_llm.invoke(
        [SystemMessage(SUPERVISOR_PROMPT)] + state["messages"]
    )
    return {"next": decision.next, "turns": state["turns"] + 1}


def researcher(state: State) -> State:
    sys_msg = SystemMessage(
        "You are a researcher. Reply with a short bulleted list of "
        "verifiable facts relevant to the user's question. No prose."
    )
    resp = worker_llm.invoke([sys_msg] + state["messages"])
    return {"messages": [resp]}


def writer(state: State) -> State:
    sys_msg = SystemMessage(
        "You are a writer. Using the facts already in the conversation, "
        "compose a concise, well-written answer to the user's question."
    )
    resp = worker_llm.invoke([sys_msg] + state["messages"])
    return {"messages": [resp]}


def pick_next(state: State) -> Literal["researcher", "writer", "__end__"]:
    return END if state["next"] == "FINISH" else state["next"]


builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("writer", writer)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", pick_next, {
    "researcher": "researcher",
    "writer": "writer",
    END: END,
})
# Workers loop back to the supervisor so it can decide what's next.
builder.add_edge("researcher", "supervisor")
builder.add_edge("writer", "supervisor")

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        print()
        for event in graph.stream(
            {"messages": [HumanMessage(content=user_input)], "next": "", "turns": 0},
            config={"recursion_limit": 12},
        ):
            for node_name, payload in event.items():
                if node_name == "supervisor":
                    print(f"[supervisor → {payload['next']}]")
                elif "messages" in payload:
                    print(f"[{node_name}]\n{payload['messages'][-1].content}\n")
