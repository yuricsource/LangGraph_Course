"""04 — Tool-calling ReAct agent.

Uses `langgraph.prebuilt.create_react_agent` to build the classic
ReAct (Reason + Act) loop in one line. The agent has two tools:
`calculator` and `current_time`. Watch the trace to see the LLM
reason, call a tool, observe the result, then answer.

Requires a tool-capable model — gemma does not reliably emit tool
calls. Set OLLAMA_TOOL_MODEL=llama3.1:latest (the default).
Run from the crash-course root:  python 04_tool_calling_react/react_agent.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from datetime import datetime

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from config import get_tool_model


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression like '17 * 23' or '(4+5)/3'."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "error: only digits, +, -, *, /, parentheses, and spaces are allowed"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"error: {e}"


@tool
def current_time() -> str:
    """Return the current local time as an ISO-8601 string."""
    return datetime.now().isoformat(timespec="seconds")


llm = get_tool_model()
agent = create_react_agent(llm, tools=[calculator, current_time])


if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = agent.invoke({"messages": [HumanMessage(content=user_input)]})

        # Show every message produced this turn so you can see tool calls.
        for msg in result["messages"]:
            role = msg.__class__.__name__.replace("Message", "")
            tool_calls = getattr(msg, "tool_calls", None)
            content = msg.content
            if tool_calls:
                for tc in tool_calls:
                    print(f"  [{role}] call → {tc['name']}({tc['args']})")
            elif content:
                print(f"  [{role}] {content}")
