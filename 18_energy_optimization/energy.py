"""18 — Energy-aware scheduling decisions.

Given the next 12 hours of electricity prices, solar output, battery
state, and a list of postponable appliances, the agent must produce
a *structured* schedule: for each appliance, decide when to run it.

The structured-output schema forces a clean JSON contract that
downstream code (scheduler / Home Assistant) can act on directly.
Run from the crash-course root:  python 18_energy_optimization/energy.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import get_tool_model
from applied_stubs import home_state, energy_prices, weather_forecast


APPLIANCES = ["dishwasher", "ev_charge", "pool_pump", "hot_water"]


class Decision(BaseModel):
    appliance: Literal["dishwasher", "ev_charge", "pool_pump", "hot_water"]
    start_hour: str = Field(description="ISO hour at which to start this appliance.")
    reason: str = Field(description="One sentence explaining the choice.")


class Schedule(BaseModel):
    decisions: list[Decision]


class State(TypedDict):
    context: str
    schedule: Schedule | None


llm = get_tool_model().with_structured_output(Schedule)


def gather(state: State) -> State:
    snap = home_state()
    ctx = (
        f"Solar now: {snap['solar_kw']} kW. Battery: {snap['battery_pct']}%.\n"
        f"Next-12h prices (cents/kWh): {[p['cents_per_kwh'] for p in energy_prices()]}\n"
        f"Forecast clouds (%): {[f['cloud_pct'] for f in weather_forecast()]}\n"
        f"Appliances to schedule: {APPLIANCES}"
    )
    return {"context": ctx}


def decide(state: State) -> State:
    schedule = llm.invoke([
        SystemMessage(
            "You are a household energy planner. Schedule each appliance to a "
            "single start_hour from the price list. Prefer hours where solar "
            "production is high (low cloud) OR price is lowest. Output one "
            "decision per appliance with a one-sentence reason."
        ),
        HumanMessage(state["context"]),
    ])
    return {"schedule": schedule}


builder = StateGraph(State)
builder.add_node("gather", gather)
builder.add_node("decide", decide)
builder.add_edge(START, "gather")
builder.add_edge("gather", "decide")
builder.add_edge("decide", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nPress Enter to plan, q to quit: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        result = graph.invoke({"context": "", "schedule": None})
        for d in result["schedule"].decisions:
            print(f"  {d.appliance:12s} → {d.start_hour}  | {d.reason}")
