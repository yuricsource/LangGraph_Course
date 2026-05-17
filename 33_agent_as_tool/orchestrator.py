"""33 — Orchestrator: a ReAct agent whose tool is a REMOTE agent.

The local agent has two tools:
  - get_time(): trivial local tool
  - ask_code_expert(question): HTTP-POSTs to the expert service from
    33_agent_as_tool/expert_server.py (or any compatible /invoke endpoint)

By varying EXPERT_URL the orchestrator can route to an expert on a
different machine, in a different datacenter, or behind a load balancer.
"""
import os
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from datetime import datetime

import httpx
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from config import get_tool_model


EXPERT_URL = os.environ.get("EXPERT_URL", "http://127.0.0.1:8001")


@tool
def get_time() -> str:
    """Return the current local time."""
    return datetime.now().isoformat(timespec="seconds")


@tool
def ask_code_expert(question: str) -> str:
    """Ask the remote code-expert service a programming question. Returns the
    expert's reply. Use this for anything about software, systems, or code."""
    try:
        r = httpx.post(f"{EXPERT_URL}/invoke", json={"input": question}, timeout=120.0)
        r.raise_for_status()
        return r.json()["output"]
    except httpx.HTTPError as e:
        return f"REMOTE_ERROR: {e}"


agent = create_react_agent(
    get_tool_model(),
    tools=[get_time, ask_code_expert],
)


if __name__ == "__main__":
    print(f"[orchestrator → expert at {EXPERT_URL}]")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        result = agent.invoke({"messages": [HumanMessage(user_input)]})
        for m in result["messages"]:
            role = m.__class__.__name__.replace("Message", "")
            for tc in getattr(m, "tool_calls", None) or []:
                print(f"  [{role}] call → {tc['name']}({tc['args']})")
            if not getattr(m, "tool_calls", None) and m.content:
                print(f"  [{role}] {m.content}")
