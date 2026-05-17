"""06 — Structured output with Pydantic.

The LLM is forced to return data that matches a Pydantic schema
instead of free-form text. The node uses
`llm.with_structured_output(Person)` so the response is parsed into
a typed object you can use programmatically.
Run from the crash-course root:  python 06_structured_output/structured.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import Optional, TypedDict

from pydantic import BaseModel, Field

from config import get_tool_model


class Person(BaseModel):
    """A single person extracted from free-form text."""

    name: str = Field(description="The person's full name")
    age: Optional[int] = Field(default=None, description="Age in years, if mentioned")
    occupation: Optional[str] = Field(default=None, description="Job or role, if mentioned")
    hobbies: list[str] = Field(default_factory=list, description="Hobbies or interests mentioned")


class State(TypedDict):
    text: str
    person: Optional[Person]


llm = get_tool_model()
structured_llm = llm.with_structured_output(Person)


def extract(state: State) -> State:
    person = structured_llm.invoke(
        f"Extract the person described in the following text. "
        f"Leave fields blank if not mentioned.\n\nText: {state['text']}"
    )
    return {"person": person}


from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("extract", extract)
builder.add_edge(START, "extract")
builder.add_edge("extract", END)
graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nDescribe someone: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = graph.invoke({"text": user_input, "person": None})
        person: Person = result["person"]
        print("\nExtracted:")
        print(f"  name      = {person.name}")
        print(f"  age       = {person.age}")
        print(f"  occupation= {person.occupation}")
        print(f"  hobbies   = {person.hobbies}")
