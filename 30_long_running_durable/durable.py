"""30 — Long-running durable workflow.

A multi-stage onboarding flow that pauses at each stage waiting for
the human to confirm. Because we use a SQLite checkpointer, the
process can crash, restart, and pick up exactly where it left off —
durable execution.

Stages: collect_name → collect_email → preferences → confirm → done.
Run from the crash-course root:  python 30_long_running_durable/durable.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt


DB_PATH = str(pathlib.Path(__file__).parent / "onboarding.sqlite")


class State(TypedDict):
    thread_id: str
    name: str
    email: str
    prefers: str
    done: bool


def collect_name(state: State) -> State:
    name = interrupt({"ask": "What is your name?"})
    return {"name": name}


def collect_email(state: State) -> State:
    email = interrupt({"ask": f"Hi {state['name']}, what email should we use?"})
    return {"email": email}


def collect_preferences(state: State) -> State:
    pref = interrupt({"ask": "Daily or weekly digest? (daily/weekly)"})
    return {"prefers": pref}


def confirm(state: State) -> State:
    ok = interrupt({
        "ask": "Looks right? [yes/no]",
        "summary": {
            "name": state["name"],
            "email": state["email"],
            "digest": state["prefers"],
        },
    })
    return {"done": ok == "yes"}


def route_done(state: State) -> Literal["__end__", "collect_name"]:
    # If they said no, restart from the top with the same thread id.
    return END if state["done"] else "collect_name"


builder = StateGraph(State)
builder.add_node("collect_name", collect_name)
builder.add_node("collect_email", collect_email)
builder.add_node("collect_preferences", collect_preferences)
builder.add_node("confirm", confirm)
builder.add_edge(START, "collect_name")
builder.add_edge("collect_name", "collect_email")
builder.add_edge("collect_email", "collect_preferences")
builder.add_edge("collect_preferences", "confirm")
builder.add_conditional_edges("confirm", route_done,
                              {END: END, "collect_name": "collect_name"})


if __name__ == "__main__":
    import uuid

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)

        existing = input("\nResume an existing thread_id (Enter for new): ").strip()
        thread_id = existing or str(uuid.uuid4())
        cfg = {"configurable": {"thread_id": thread_id}}
        print(f"[thread_id: {thread_id}]  (save this and you can resume later)")

        if existing:
            state = graph.get_state(cfg)
            print(f"[resume point: {state.next!r}]")
            result = graph.invoke(None, config=cfg)
        else:
            result = graph.invoke({
                "thread_id": thread_id, "name": "", "email": "",
                "prefers": "", "done": False,
            }, config=cfg)

        while True:
            ints = result.get("__interrupt__")
            if not ints:
                break
            ev = ints[0].value
            answer = input(f"{ev['ask']} > ").strip()
            if answer.lower() in {"exit", "quit", "q"}:
                print("Paused. Re-run with the thread_id above to resume.")
                break
            result = graph.invoke(Command(resume=answer), config=cfg)

        if result.get("done"):
            print("\nOnboarding complete.")
