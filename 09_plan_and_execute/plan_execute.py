"""09 — Plan-and-execute.

The agent first writes a numbered plan, then a worker executes the
steps one at a time, then a replanner inspects the remaining steps
and either updates the plan or emits a final answer.

This is the classic 'plan → act → replan' loop popularized by
LangChain's plan-and-execute notebook.
Run from the crash-course root:  python 09_plan_and_execute/plan_execute.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict, Union

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model


class State(TypedDict):
    task: str
    plan: list[str]
    past_steps: list[tuple[str, str]]   # (step, result) pairs
    answer: str


class Plan(BaseModel):
    """Numbered plan of steps to complete the task."""
    steps: list[str] = Field(description="Concrete steps in execution order")


class Replan(BaseModel):
    """Either a new remaining plan, or a final answer if the task is done."""
    new_plan: list[str] = Field(
        default_factory=list,
        description="Remaining steps. Empty list means the task is done.",
    )
    answer: str = Field(
        default="",
        description="The final answer if the task is complete; otherwise empty.",
    )


llm = get_tool_model()
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(Replan)


def planner(state: State) -> State:
    plan = planner_llm.invoke([
        SystemMessage(
            "You are a planner. Given the user's task, produce a short "
            "ordered plan (3-6 steps). Each step should be concrete and "
            "self-contained — a single LLM call should be able to complete it."
        ),
        HumanMessage(state["task"]),
    ])
    return {"plan": plan.steps, "past_steps": []}


def executor(state: State) -> State:
    step = state["plan"][0]
    history = "\n".join(f"- {s}: {r}" for s, r in state["past_steps"]) or "(none yet)"
    result = llm.invoke([
        SystemMessage(
            f"You are executing step-by-step against this overall task: "
            f"{state['task']}\n\nWork already done:\n{history}\n\n"
            f"Now do exactly this step and reply with just the result. "
            f"Be brief and concrete."
        ),
        HumanMessage(step),
    ]).content
    return {"past_steps": state["past_steps"] + [(step, result)]}


def replanner(state: State) -> State:
    history = "\n".join(f"- {s}: {r}" for s, r in state["past_steps"])
    decision = replanner_llm.invoke([
        SystemMessage(
            "You are a replanner. Decide if the task is complete given "
            "the work so far. If yes, set answer to the final response. "
            "If no, set new_plan to the remaining steps (omit completed ones)."
        ),
        HumanMessage(f"Task: {state['task']}\n\nWork so far:\n{history}"),
    ])
    if decision.answer and not decision.new_plan:
        return {"answer": decision.answer, "plan": []}
    return {"plan": decision.new_plan}


def done_or_continue(state: State) -> Literal["executor", "__end__"]:
    return END if not state["plan"] else "executor"


builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("executor", executor)
builder.add_node("replanner", replanner)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_edge("executor", "replanner")
builder.add_conditional_edges("replanner", done_or_continue, {
    "executor": "executor",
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
            {"task": user_input, "plan": [], "past_steps": [], "answer": ""},
            config={"recursion_limit": 30},
        ):
            for node_name, payload in event.items():
                if node_name == "planner":
                    print("[plan]")
                    for i, s in enumerate(payload["plan"], 1):
                        print(f"  {i}. {s}")
                elif node_name == "executor":
                    step, result = payload["past_steps"][-1]
                    print(f"[did] {step}\n      → {result}")
                elif node_name == "replanner":
                    if payload.get("answer"):
                        print(f"\n[answer] {payload['answer']}")
                    elif payload.get("plan"):
                        print("[replan] remaining:")
                        for i, s in enumerate(payload["plan"], 1):
                            print(f"  {i}. {s}")
                final = payload
