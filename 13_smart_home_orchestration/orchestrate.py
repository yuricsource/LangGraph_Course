"""13 — Smart home orchestration.

ReAct agent that decides how to respond to 'the house feels hot':
inspects indoor/outdoor temp, weather forecast, solar production and
energy price, then takes one of: close blinds, run AC, or wait.

All home data comes from `applied_stubs.py`; in a real deployment you
would point the tool bodies at Home Assistant's REST or websocket API.
Run from the crash-course root:  python 13_smart_home_orchestration/orchestrate.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from config import get_tool_model
from applied_stubs import (
    home_state, weather_forecast, energy_prices,
    hass_call_service, home_action_log, reset_home_log,
)


@tool
def get_home_state() -> dict:
    """Return the current indoor temp, occupancy, blinds, AC, solar, etc."""
    return home_state()


@tool
def get_weather_forecast() -> list[dict]:
    """Return the next 6 hours of weather forecast."""
    return weather_forecast()


@tool
def get_energy_prices() -> list[dict]:
    """Return the next 12 hours of hourly electricity tariff in cents/kWh."""
    return energy_prices()


@tool
def close_blinds(zone: str) -> str:
    """Close blinds in the given zone (e.g. 'south_living', 'west_bedroom')."""
    return hass_call_service("cover.close", entity=f"cover.{zone}")


@tool
def run_ac(zone: str, target_c: float) -> str:
    """Turn on the AC in the given zone to a target temperature in Celsius."""
    return hass_call_service("climate.set_temperature", entity=f"climate.{zone}", temperature=target_c)


@tool
def wait_and_recheck(reason: str) -> str:
    """Take no action right now and explain why."""
    return hass_call_service("noop", reason=reason)


agent = create_react_agent(
    get_tool_model(),
    tools=[get_home_state, get_weather_forecast, get_energy_prices,
           close_blinds, run_ac, wait_and_recheck],
)


if __name__ == "__main__":
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        reset_home_log()
        result = agent.invoke({"messages": [HumanMessage(content=user_input)]})

        for m in result["messages"]:
            role = m.__class__.__name__.replace("Message", "")
            for tc in getattr(m, "tool_calls", None) or []:
                print(f"  [{role}] call → {tc['name']}({tc['args']})")
            if not getattr(m, "tool_calls", None) and m.content:
                print(f"  [{role}] {m.content}")

        log = home_action_log()
        if log:
            print("\n[actions taken]")
            for a in log:
                print(f"  - {a.name} {a.args}")
