"""36 — Research panel review with revision rounds.

A proposal (paper abstract, product spec, research idea) goes through
three specialists in sequence. Each specialist can do its own web
search to bring in fresh evidence, then writes a critique. After each
specialist, the AUTHOR (an LLM) revises the proposal in light of the
critique. After all three rounds, the final revised version + the
full review trail is returned.
Run from the crash-course root:  python 36_research_panel_review/panel.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict

from ddgs import DDGS
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from config import get_tool_model, get_chat_model


@tool
def web_search(query: str) -> list[dict]:
    """Live DuckDuckGo search; returns up to 5 {title, snippet, url}."""
    try:
        results = list(DDGS().text(query, max_results=5))
        return [{"title": r.get("title", ""),
                 "snippet": r.get("body", "")[:300],
                 "url": r.get("href", "")} for r in results]
    except Exception as e:
        return [{"title": "search error", "snippet": str(e), "url": ""}]


def specialist(role_prompt: str):
    return create_react_agent(
        get_tool_model(),
        tools=[web_search],
        prompt=SystemMessage(role_prompt),
    )


technical_reviewer = specialist(
    "You are a senior technical reviewer. Critique the proposal for "
    "feasibility, correctness, scalability, and reproducibility. "
    "Cite at least one search-backed fact. 4-6 sentences."
)
ethics_reviewer = specialist(
    "You are an ethics reviewer. Critique the proposal for fairness, "
    "privacy, dual-use, and societal impact. Cite at least one "
    "search-backed reference (paper, regulation, incident). 4-6 sentences."
)
business_reviewer = specialist(
    "You are a business analyst. Critique the proposal for market fit, "
    "ROI, competitive position, and adoption risk. Cite at least one "
    "search-backed market fact. 4-6 sentences."
)


author_llm = get_chat_model()


class State(TypedDict):
    proposal: str
    messages: Annotated[list[AnyMessage], add_messages]
    revision_count: int
    final: str


def run_reviewer(role: str, agent):
    def node(state: State) -> State:
        res = agent.invoke({"messages": [
            SystemMessage(f"Proposal:\n{state['proposal']}"), *state["messages"],
        ]})
        m = res["messages"][-1]
        m.content = f"[{role.upper()} REVIEW] {m.content}"
        return {"messages": [m]}
    return node


def revise(state: State) -> State:
    last_review = state["messages"][-1].content
    new_proposal = author_llm.invoke([
        SystemMessage(
            "You are the author. Revise the proposal to address the latest "
            "review. Keep what works, fix what was criticised. Output ONLY "
            "the revised proposal text."
        ),
        HumanMessage(f"Current proposal:\n{state['proposal']}\n\n"
                     f"Latest review:\n{last_review}"),
    ]).content
    return {"proposal": new_proposal,
            "revision_count": state["revision_count"] + 1,
            "messages": [SystemMessage(f"[REVISION #{state['revision_count'] + 1}] "
                                       f"proposal updated.")]}


def finalize(state: State) -> State:
    return {"final": state["proposal"]}


builder = StateGraph(State)
builder.add_node("technical", run_reviewer("technical", technical_reviewer))
builder.add_node("revise1", revise)
builder.add_node("ethics", run_reviewer("ethics", ethics_reviewer))
builder.add_node("revise2", revise)
builder.add_node("business", run_reviewer("business", business_reviewer))
builder.add_node("revise3", revise)
builder.add_node("finalize", finalize)

builder.add_edge(START, "technical")
builder.add_edge("technical", "revise1")
builder.add_edge("revise1", "ethics")
builder.add_edge("ethics", "revise2")
builder.add_edge("revise2", "business")
builder.add_edge("business", "revise3")
builder.add_edge("revise3", "finalize")
builder.add_edge("finalize", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        text = input("\nProposal (or 'demo' for a sample, q to quit):\n")
        if text.lower() in {"exit", "quit", "q"}:
            break
        if text.lower() == "demo":
            text = ("We propose an open-source RAG system that indexes private "
                    "company documents AND scrapes public competitor websites "
                    "nightly. Users query a chat UI; the system returns answers "
                    "with citations.")
        for event in graph.stream({
            "proposal": text, "messages": [], "revision_count": 0, "final": "",
        }, config={"recursion_limit": 40}):
            for node, payload in event.items():
                if node in {"technical", "ethics", "business"}:
                    print(f"\n{payload['messages'][-1].content}")
                elif node == "finalize":
                    print(f"\n=== Final proposal (after {3} revisions) ===\n{payload['final']}")
