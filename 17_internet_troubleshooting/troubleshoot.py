"""17 — Multi-step internet troubleshooting.

ReAct agent with diagnostic tools: ping multiple targets, inspect
the router's local status, check the ISP's status page, fetch
router logs, and (only as a last resort) reboot the router.
Run from the crash-course root:  python 17_internet_troubleshooting/troubleshoot.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from config import get_tool_model
from applied_stubs import ping, network_status, isp_status_page, fetch_logs, reboot_router


@tool
def ping_host(host: str) -> dict:
    """Ping a host and return latency (ms) and packet loss (%). Hosts you can try:
    8.8.8.8, 1.1.1.1, router.local, isp-gw."""
    return ping(host)


@tool
def router_status() -> dict:
    """Local router stats: WAN link state, throughput, client count, error counters."""
    return network_status()


@tool
def isp_status() -> str:
    """Fetch the ISP's public status page (one-line summary)."""
    return isp_status_page()


@tool
def router_logs(lines: int = 20) -> list[str]:
    """Last N lines of router system log."""
    return fetch_logs("router", lines)


@tool
def restart_router() -> str:
    """LAST RESORT: schedule a router reboot. Use only after confirming hardware-side issues."""
    return reboot_router()


agent = create_react_agent(
    get_tool_model(),
    tools=[ping_host, router_status, isp_status, router_logs, restart_router],
    prompt=SystemMessage(
        "You are a careful network-troubleshooting assistant. Diagnose step by step: "
        "first verify reachability via ping, then inspect router status, then ISP status, "
        "then logs. Only suggest restart_router if you have evidence of a local hardware issue. "
        "Summarise your conclusion in 2-3 sentences at the end."
    ),
)


if __name__ == "__main__":
    while True:
        user_input = input("\nProblem: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]})
        for m in result["messages"]:
            role = m.__class__.__name__.replace("Message", "")
            for tc in getattr(m, "tool_calls", None) or []:
                print(f"  [{role}] call → {tc['name']}({tc['args']})")
            if not getattr(m, "tool_calls", None) and m.content:
                print(f"  [{role}] {m.content}")
