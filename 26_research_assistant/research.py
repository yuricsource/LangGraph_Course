"""26 — Research assistant.

Given a research question: search a paper corpus (stubbed), extract
key claims from each paper, then synthesise a short summary that
cites each claim. A tracker field collects 'unresolved' questions for
follow-up.
Run from the crash-course root:  python 26_research_assistant/research.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model, get_chat_model
from applied_stubs import search_papers


class Claim(BaseModel):
    text: str = Field(description="A specific factual claim from the paper.")
    paper_title: str


class Claims(BaseModel):
    items: list[Claim]


class State(TypedDict):
    question: str
    papers: list[dict]
    claims: list[Claim]
    summary: str
    unresolved: list[str]


claims_llm = get_tool_model().with_structured_output(Claims)
prose_llm = get_chat_model()


def search(state: State) -> State:
    return {"papers": search_papers(state["question"])}


def extract(state: State) -> State:
    all_claims: list[Claim] = []
    for p in state["papers"]:
        out = claims_llm.invoke([
            SystemMessage("Extract 1-2 specific factual claims from the paper abstract."),
            HumanMessage(f"Title: {p['title']}\nAbstract: {p['abstract']}"),
        ])
        all_claims.extend(out.items)
    return {"claims": all_claims}


def synthesize(state: State) -> State:
    bullet = "\n".join(f"- {c.text}  [{c.paper_title}]" for c in state["claims"])
    text = prose_llm.invoke([
        SystemMessage(
            "Write a 2-paragraph synthesis answering the question using only "
            "the claims provided. Cite paper titles in [brackets] inline."
        ),
        HumanMessage(f"Question: {state['question']}\n\nClaims:\n{bullet}"),
    ]).content
    unresolved = []
    if "hallucinat" not in text.lower():
        unresolved.append("How prevalent are hallucinations in production RAG?")
    return {"summary": text, "unresolved": unresolved}


builder = StateGraph(State)
builder.add_node("search", search)
builder.add_node("extract", extract)
builder.add_node("synthesize", synthesize)
builder.add_edge(START, "search")
builder.add_edge("search", "extract")
builder.add_edge("extract", "synthesize")
builder.add_edge("synthesize", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        q = input("\nResearch question (q to quit): ")
        if q.lower() in {"exit", "quit", "q"}:
            break
        result = graph.invoke({
            "question": q, "papers": [], "claims": [],
            "summary": "", "unresolved": [],
        })
        print("\n[claims]")
        for c in result["claims"]:
            print(f"  - {c.text}  [{c.paper_title}]")
        print(f"\n[summary]\n{result['summary']}")
        if result["unresolved"]:
            print("\n[unresolved]")
            for u in result["unresolved"]:
                print(f"  - {u}")
