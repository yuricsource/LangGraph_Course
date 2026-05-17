"""33 — The 'expert' service the orchestrator will call.

Same shape as 32_http_served_graph/server.py but with a system prompt
that turns the graph into a focused 'code expert' — answers ONLY
about programming. Run on a separate machine; the orchestrator
treats it as a remote tool.
"""
import os
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict

from fastapi import FastAPI
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from config import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = get_chat_model()

EXPERT_PROMPT = SystemMessage(
    "You are a senior software engineer. Answer only programming questions. "
    "If the question is not about software, code, or systems, reply: "
    "'OUT_OF_SCOPE: I only answer programming questions.' Keep replies under 6 sentences."
)


def expert(state: State) -> State:
    return {"messages": [llm.invoke([EXPERT_PROMPT, *state["messages"]])]}


builder = StateGraph(State)
builder.add_node("expert", expert)
builder.add_edge(START, "expert")
builder.add_edge("expert", END)
graph = builder.compile()


app = FastAPI(title="Code expert service")


class Q(BaseModel):
    input: str


class A(BaseModel):
    output: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/invoke", response_model=A)
def invoke(q: Q) -> A:
    result = graph.invoke({"messages": [HumanMessage(q.input)]})
    return A(output=result["messages"][-1].content)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
