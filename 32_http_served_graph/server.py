"""32 — Server: expose a LangGraph as a FastAPI microservice.

Wraps a small ChatOllama-backed graph in a FastAPI app. Clients
anywhere on the network POST to /invoke with JSON {"input": "..."}
and get back JSON {"output": "..."}.

Run from the crash-course root:
  .venv/bin/python 32_http_served_graph/server.py
The server listens on 0.0.0.0:8000 by default — set PORT to change.
"""
import os
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Annotated, TypedDict

from fastapi import FastAPI
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from config import get_chat_model


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = get_chat_model()


def chatbot(state: State) -> State:
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()


# ---------- HTTP layer --------------------------------------------------

app = FastAPI(title="LangGraph Crash Course — served graph", version="1.0")


class InvokeRequest(BaseModel):
    input: str


class InvokeResponse(BaseModel):
    output: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/invoke", response_model=InvokeResponse)
def invoke(req: InvokeRequest) -> InvokeResponse:
    result = graph.invoke({"messages": [HumanMessage(req.input)]})
    return InvokeResponse(output=result["messages"][-1].content)


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
