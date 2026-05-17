"""34 — Product-launch debate (3 agents + moderator + web search).

Three roles argue about whether the company should launch a new
product: CEO (revenue/strategy), CTO (technical risk), CMO (market
fit). Each can call `web_search(query)` to bring real, up-to-date
info into the debate. A moderator picks the next speaker; after a
turn cap the debate ends with a written summary.
Run from the crash-course root:  python 34_debate_product_launch/debate.py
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


MAX_TURNS = 6


@tool
def web_search(query: str) -> list[dict]:
    """Search the live web (DuckDuckGo) and return up to 5 results
    as {title, snippet, url}. Use for market data, competitor info,
    technical references, or any fact you want to back up."""
    try:
        results = list(DDGS().text(query, max_results=5))
        return [{"title": r.get("title", ""),
                 "snippet": r.get("body", "")[:300],
                 "url": r.get("href", "")} for r in results]
    except Exception as e:
        return [{"title": "search error", "snippet": str(e), "url": ""}]


def _role_agent(role_prompt: str):
    """Each debater is a ReAct sub-agent so it can do its own web searches."""
    return create_react_agent(
        get_tool_model(),
        tools=[web_search],
        prompt=SystemMessage(role_prompt),
    )


ceo_agent = _role_agent(
    "You are the CEO. You weigh revenue, strategy, brand, and timing. "
    "Argue your stance in 4-6 sentences. Cite specifics from web_search "
    "when possible. Address the previous speakers by their role."
)
cto_agent = _role_agent(
    "You are the CTO. You weigh engineering effort, technical risk, "
    "scalability, and security. 4-6 sentences. Use web_search to back up "
    "technical claims (libraries, benchmarks, vulnerabilities)."
)
cmo_agent = _role_agent(
    "You are the CMO. You weigh market fit, competition, customer demand, "
    "and messaging. 4-6 sentences. Use web_search for competitor moves and "
    "market trends."
)


class Pick(BaseModel):
    next: Literal["ceo", "cto", "cmo", "FINISH"] = Field(
        description="Who speaks next, or FINISH to close the debate."
    )


moderator_llm = get_tool_model().with_structured_output(Pick)
summary_llm = get_chat_model()


class State(TypedDict):
    topic: str
    messages: Annotated[list[AnyMessage], add_messages]
    next: str
    turns: int
    summary: str


def moderator(state: State) -> State:
    if state["turns"] >= MAX_TURNS:
        return {"next": "FINISH", "turns": state["turns"] + 1}
    pick = moderator_llm.invoke([
        SystemMessage(
            "You moderate a debate between the CEO, CTO, and CMO about a "
            "product launch. Choose who should speak next so each side "
            "gets a turn and the discussion progresses. Pick FINISH once "
            "all three roles have weighed in at least once and a position "
            "is clear."
        ),
        HumanMessage(f"Topic: {state['topic']}"),
        *state["messages"],
    ])
    return {"next": pick.next, "turns": state["turns"] + 1}


def _speaker(role: str, agent):
    def node(state: State) -> State:
        result = agent.invoke({"messages": [
            SystemMessage(f"Topic for debate: {state['topic']}"),
            *state["messages"],
        ]})
        reply = result["messages"][-1]
        # Tag the speaker's role in the message content so others can see it.
        reply.content = f"[{role.upper()}] {reply.content}"
        return {"messages": [reply]}
    return node


def summarize(state: State) -> State:
    text = summary_llm.invoke([
        SystemMessage(
            "You are the meeting note-taker. Summarise the debate in three "
            "short paragraphs: (1) consensus, (2) outstanding disagreements, "
            "(3) recommended next steps."
        ),
        HumanMessage(f"Topic: {state['topic']}"),
        *state["messages"],
    ]).content
    return {"summary": text}


def pick(state: State) -> Literal["ceo", "cto", "cmo", "summarize"]:
    return "summarize" if state["next"] == "FINISH" else state["next"]


builder = StateGraph(State)
builder.add_node("moderator", moderator)
builder.add_node("ceo", _speaker("ceo", ceo_agent))
builder.add_node("cto", _speaker("cto", cto_agent))
builder.add_node("cmo", _speaker("cmo", cmo_agent))
builder.add_node("summarize", summarize)
builder.add_edge(START, "moderator")
builder.add_conditional_edges("moderator", pick, {
    "ceo": "ceo", "cto": "cto", "cmo": "cmo", "summarize": "summarize",
})
for r in ("ceo", "cto", "cmo"):
    builder.add_edge(r, "moderator")
builder.add_edge("summarize", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        topic = input("\nProduct-launch topic (q to quit): ")
        if topic.lower() in {"exit", "quit", "q"}:
            break
        for event in graph.stream(
            {"topic": topic, "messages": [], "next": "", "turns": 0, "summary": ""},
            config={"recursion_limit": 30},
        ):
            for node, payload in event.items():
                if node == "moderator":
                    print(f"\n[moderator → {payload['next']}]")
                elif node in {"ceo", "cto", "cmo"}:
                    print(f"\n{payload['messages'][-1].content}")
                elif node == "summarize":
                    print(f"\n=== Summary ===\n{payload['summary']}")
