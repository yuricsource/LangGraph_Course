"""11 — Reflection / self-critique loop.

A 'generator' node writes a draft answer; a 'reflector' node critiques
it. If the reflector approves (the structured output's `approved`
field is True) or we hit max_iterations, the graph ends; otherwise
the critique is fed back to the generator for a revision.
Run from the crash-course root:  python 11_reflection_loop/reflection.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_chat_model, get_tool_model


MAX_ITERATIONS = 3


class State(TypedDict):
    task: str
    draft: str
    critique: str
    approved: bool
    iteration: int


class Critique(BaseModel):
    """Structured reflection on a draft."""
    approved: bool = Field(description="True if the draft is ready, False if it needs another revision")
    critique: str = Field(description="Specific, actionable feedback for the next revision")


llm = get_chat_model()
# The critic uses with_structured_output — needs a tool-capable model.
critic_llm = get_tool_model().with_structured_output(Critique)


def generator(state: State) -> State:
    if state["iteration"] == 0:
        prompt = f"Write a first-draft answer for: {state['task']}\n\nAim for ~120 words."
    else:
        prompt = (
            f"Revise your previous draft using this critique. Keep what works, fix what doesn't.\n\n"
            f"Task: {state['task']}\n\n"
            f"Previous draft:\n{state['draft']}\n\n"
            f"Critique:\n{state['critique']}\n\n"
            f"Produce the revised answer only."
        )
    draft = llm.invoke([HumanMessage(prompt)]).content
    return {"draft": draft, "iteration": state["iteration"] + 1}


def reflector(state: State) -> State:
    result = critic_llm.invoke([
        SystemMessage(
            "You are a strict editor. Read the draft and decide if it fully "
            "answers the task with no obvious flaws. Set approved=True only "
            "if the draft is genuinely good. Otherwise give one short, "
            "specific paragraph of actionable feedback."
        ),
        HumanMessage(f"Task: {state['task']}\n\nDraft:\n{state['draft']}"),
    ])
    return {"approved": result.approved, "critique": result.critique}


def keep_going(state: State) -> Literal["generator", "__end__"]:
    if state["approved"] or state["iteration"] >= MAX_ITERATIONS:
        return END
    return "generator"


builder = StateGraph(State)
builder.add_node("generator", generator)
builder.add_node("reflector", reflector)

builder.add_edge(START, "generator")
builder.add_edge("generator", "reflector")
builder.add_conditional_edges("reflector", keep_going, {
    "generator": "generator",
    END: END,
})

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nTask: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        print()
        final = None
        for event in graph.stream(
            {"task": user_input, "draft": "", "critique": "", "approved": False, "iteration": 0},
        ):
            for node_name, payload in event.items():
                if node_name == "generator":
                    print(f"[draft #{payload['iteration']}]\n{payload['draft']}\n")
                elif node_name == "reflector":
                    status = "APPROVED" if payload["approved"] else "REVISE"
                    print(f"[reflector → {status}] {payload['critique']}\n")
                final = payload
