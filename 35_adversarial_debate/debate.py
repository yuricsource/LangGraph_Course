"""35 — Adversarial debate: PRO vs CON + judge.

Two opposing advocates take turns making their case, each backed by
its own web_search calls. After N rounds, a JUDGE delivers a verdict
based on the strength of evidence cited. Classic adversarial setup.
Run from the crash-course root:  python 35_adversarial_debate/debate.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, Literal, TypedDict

from ddgs import DDGS
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model


ROUNDS = 2   # each side gets ROUNDS turns


@tool
def web_search(query: str) -> list[dict]:
    """Search the live web (DuckDuckGo). Returns up to 5
    {title, snippet, url}. Use for facts that support your side."""
    try:
        results = list(DDGS().text(query, max_results=5))
        return [{"title": r.get("title", ""),
                 "snippet": r.get("body", "")[:300],
                 "url": r.get("href", "")} for r in results]
    except Exception as e:
        return [{"title": "search error", "snippet": str(e), "url": ""}]


pro_agent = create_react_agent(
    get_tool_model(),
    tools=[web_search],
    prompt=SystemMessage(
        "You are the PRO debater. Argue FOR the proposition in 3-5 sentences. "
        "Cite at least one specific fact from web_search per turn. "
        "Address and rebut the CON's previous point if there is one."
    ),
)

con_agent = create_react_agent(
    get_tool_model(),
    tools=[web_search],
    prompt=SystemMessage(
        "You are the CON debater. Argue AGAINST the proposition in 3-5 sentences. "
        "Cite at least one specific fact from web_search per turn. "
        "Address and rebut the PRO's previous point if there is one."
    ),
)


class Verdict(BaseModel):
    winner: Literal["pro", "con", "tie"] = Field(
        description="Which side made the stronger evidence-backed case."
    )
    rationale: str = Field(description="Two-sentence rationale citing specifics.")


judge_llm = get_tool_model().with_structured_output(Verdict)


class State(TypedDict):
    proposition: str
    messages: Annotated[list[AnyMessage], add_messages]
    round: int
    verdict: Verdict | None


def pro_speak(state: State) -> State:
    res = pro_agent.invoke({"messages": [
        SystemMessage(f"Proposition: {state['proposition']}"), *state["messages"],
    ]})
    m = res["messages"][-1]
    m.content = f"[PRO #{state['round'] + 1}] {m.content}"
    return {"messages": [m]}


def con_speak(state: State) -> State:
    res = con_agent.invoke({"messages": [
        SystemMessage(f"Proposition: {state['proposition']}"), *state["messages"],
    ]})
    m = res["messages"][-1]
    m.content = f"[CON #{state['round'] + 1}] {m.content}"
    return {"messages": [m], "round": state["round"] + 1}


def judge(state: State) -> State:
    v = judge_llm.invoke([
        SystemMessage(
            "You are the judge. Read the full transcript and decide which "
            "side made the stronger EVIDENCE-BACKED case (cited search "
            "results count more than assertions)."
        ),
        HumanMessage(f"Proposition: {state['proposition']}"),
        *state["messages"],
    ])
    return {"verdict": v}


def keep_going(state: State) -> Literal["pro_speak", "judge"]:
    return "judge" if state["round"] >= ROUNDS else "pro_speak"


builder = StateGraph(State)
builder.add_node("pro_speak", pro_speak)
builder.add_node("con_speak", con_speak)
builder.add_node("judge", judge)
builder.add_edge(START, "pro_speak")
builder.add_edge("pro_speak", "con_speak")
builder.add_conditional_edges("con_speak", keep_going,
                              {"pro_speak": "pro_speak", "judge": "judge"})
builder.add_edge("judge", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        prop = input("\nProposition (q to quit): ")
        if prop.lower() in {"exit", "quit", "q"}:
            break
        for event in graph.stream(
            {"proposition": prop, "messages": [], "round": 0, "verdict": None},
            config={"recursion_limit": 30},
        ):
            for node, payload in event.items():
                if node in {"pro_speak", "con_speak"}:
                    print(f"\n{payload['messages'][-1].content}")
                elif node == "judge" and payload.get("verdict"):
                    v = payload["verdict"]
                    print(f"\n=== Verdict: {v.winner.upper()} ===")
                    print(v.rationale)
