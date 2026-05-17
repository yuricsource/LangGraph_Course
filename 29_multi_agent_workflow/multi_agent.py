"""29 — Four-agent workflow: planner / researcher / executor / critic.

Extends the supervisor pattern (example 08) to four specialist roles
with explicit ordering: planner produces a plan, researcher gathers
facts, executor turns facts into an answer, critic approves or rejects.
The supervisor LLM picks who acts next, with a hard turn cap.
Run from the crash-course root:  python 29_multi_agent_workflow/multi_agent.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model


MAX_TURNS = 6


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next: str
    turns: int
    saw_plan: bool
    saw_research: bool
    saw_exec: bool
    approved: bool


class Route(BaseModel):
    next: Literal["planner", "researcher", "executor", "critic", "FINISH"] = Field(
        description="Which agent acts next."
    )


supervisor_llm = get_tool_model().with_structured_output(Route)
worker_llm = get_chat_model()


SUPERVISOR_PROMPT = (
    "You orchestrate four agents:\n"
    "1. planner: writes a short numbered plan (call first)\n"
    "2. researcher: gathers facts after the plan exists\n"
    "3. executor: produces the answer from the facts\n"
    "4. critic: judges the answer; if 'approve' you can FINISH\n"
    "Follow that order. Once the critic has approved, respond with FINISH."
)


def supervisor(state: State) -> State:
    if state["turns"] >= MAX_TURNS or state["approved"]:
        return {"next": "FINISH", "turns": state["turns"] + 1}
    d = supervisor_llm.invoke([SystemMessage(SUPERVISOR_PROMPT), *state["messages"]])
    return {"next": d.next, "turns": state["turns"] + 1}


def _worker(role: str, instruction: str):
    def node(state: State) -> State:
        msg = worker_llm.invoke([SystemMessage(instruction), *state["messages"]])
        flags = {}
        if role == "planner": flags["saw_plan"] = True
        if role == "researcher": flags["saw_research"] = True
        if role == "executor": flags["saw_exec"] = True
        return {"messages": [msg], **flags}
    return node


def critic(state: State) -> State:
    text = worker_llm.invoke([
        SystemMessage("You are the critic. Reply with 'APPROVE: ...' or 'REVISE: ...'."),
        *state["messages"],
    ]).content
    return {"messages": [HumanMessage(text)], "approved": text.strip().lower().startswith("approve")}


planner = _worker("planner", "You are the planner. Produce a 3-step plan for the user's request. Numbered list, no prose.")
researcher = _worker("researcher", "You are the researcher. Give a short bulleted list of facts relevant to the plan.")
executor = _worker("executor", "You are the executor. Using the facts above, produce the final answer in 1 short paragraph.")


def pick(state: State) -> Literal["planner", "researcher", "executor", "critic", "__end__"]:
    return END if state["next"] == "FINISH" else state["next"]


builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
builder.add_node("planner", planner)
builder.add_node("researcher", researcher)
builder.add_node("executor", executor)
builder.add_node("critic", critic)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", pick, {
    "planner": "planner", "researcher": "researcher",
    "executor": "executor", "critic": "critic", END: END,
})
for w in ("planner", "researcher", "executor", "critic"):
    builder.add_edge(w, "supervisor")

graph = builder.compile()


if __name__ == "__main__":
    while True:
        q = input("\nYou: ")
        if q.lower() in {"exit", "quit", "q"}:
            break
        for event in graph.stream({
            "messages": [HumanMessage(q)], "next": "", "turns": 0,
            "saw_plan": False, "saw_research": False, "saw_exec": False,
            "approved": False,
        }, config={"recursion_limit": 20}):
            for name, payload in event.items():
                if name == "supervisor":
                    print(f"[supervisor → {payload['next']}]")
                elif "messages" in payload:
                    print(f"[{name}] {payload['messages'][-1].content[:400]}")
