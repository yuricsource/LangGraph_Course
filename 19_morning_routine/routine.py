"""19 — Morning routine with day-type branching.

A router classifies the current day as 'weekday', 'weekend', or
'holiday' (deterministically, via the date — no LLM needed for this),
then a specialist node runs the appropriate sequence of stubbed
actions: lights, blinds, coffee, weather, calendar, traffic, etc.
Run from the crash-course root:  python 19_morning_routine/routine.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from datetime import date
from typing import Literal, TypedDict

from langgraph.graph import StateGraph, START, END

from applied_stubs import (
    calendar_today, weather_forecast,
    hass_call_service, home_action_log, reset_home_log,
)


HOLIDAYS_2026 = {date(2026, 1, 1), date(2026, 7, 4), date(2026, 12, 25)}


class State(TypedDict):
    day_type: str
    summary: list[str]


def classify_day(state: State) -> State:
    today = date.today()
    if today in HOLIDAYS_2026:
        return {"day_type": "holiday"}
    if today.weekday() >= 5:
        return {"day_type": "weekend"}
    return {"day_type": "weekday"}


def weekday_routine(state: State) -> State:
    hass_call_service("light.turn_on",   entity="light.bedroom", brightness=180)
    hass_call_service("cover.open",      entity="cover.bedroom")
    hass_call_service("switch.turn_on",  entity="switch.coffee_machine")
    summary = [
        f"Forecast: {weather_forecast()[0]['temp_c']:.1f}°C, "
        f"{weather_forecast()[0]['cloud_pct']}% cloud",
        f"First meeting: {calendar_today()[0]['title']} at {calendar_today()[0]['start']}",
        "Traffic: 22 min to office (avg)",
    ]
    return {"summary": summary}


def weekend_routine(state: State) -> State:
    hass_call_service("light.turn_on",   entity="light.bedroom", brightness=90)
    hass_call_service("media_player.play", entity="media_player.bedroom",
                      playlist="weekend_chill")
    return {"summary": ["No alarms today. Enjoy the morning."]}


def holiday_routine(state: State) -> State:
    hass_call_service("scene.activate", entity="scene.holiday_mode")
    return {"summary": ["Holiday mode active. Lights warm, no calendar reminders."]}


def pick_routine(state: State) -> Literal["weekday", "weekend", "holiday"]:
    return state["day_type"]


builder = StateGraph(State)
builder.add_node("classify", classify_day)
builder.add_node("weekday", weekday_routine)
builder.add_node("weekend", weekend_routine)
builder.add_node("holiday", holiday_routine)
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", pick_routine, {
    "weekday": "weekday", "weekend": "weekend", "holiday": "holiday",
})
builder.add_edge("weekday", END)
builder.add_edge("weekend", END)
builder.add_edge("holiday", END)

graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nPress Enter for the morning routine, q to quit: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        reset_home_log()
        result = graph.invoke({"day_type": "", "summary": []})
        print(f"\n[day type: {result['day_type']}]")
        for line in result["summary"]:
            print(f"  • {line}")
        print("\n[actions taken]")
        for a in home_action_log():
            print(f"  - {a.name} {a.args}")
