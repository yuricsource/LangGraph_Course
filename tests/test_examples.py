"""Integration tests for all 12 crash-course examples.

Each test imports the example module (so the graph is constructed),
invokes it with a fixed prompt against the live Ollama server, and
asserts the result has the expected shape. Tests are skipped if
Ollama isn't reachable or the required model isn't installed.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from tests.conftest import load_example, requires_model, requires_ollama

pytestmark = [requires_ollama, pytest.mark.timeout(600)]


# ---------- 01 — basic chatbot ---------------------------------------------

@requires_model("gemma4")
def test_01_basic_chatbot():
    mod = load_example("01_basic_chatbot/chatbot.py")
    result = mod.graph.invoke({"messages": [HumanMessage("Say hi in 3 words.")]})
    msgs = result["messages"]
    assert len(msgs) == 2
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage)
    assert msgs[1].content.strip()


# ---------- 02 — streaming chatbot -----------------------------------------

@requires_model("gemma4")
def test_02_streaming_chatbot():
    mod = load_example("02_streaming_chatbot/chatbot.py")
    chunks = list(
        mod.graph.stream(
            {"messages": [HumanMessage("Count from 1 to 3.")]},
            stream_mode="messages",
        )
    )
    assert len(chunks) >= 1
    text = "".join(c.content for c, _ in chunks)
    assert text.strip()


# ---------- 03 — conditional routing ---------------------------------------

@requires_model("gemma4")
@pytest.mark.parametrize("prompt,expected", [
    ("what is 17 * 23?", "math"),
    ("translate 'good morning' to japanese", "translate"),
])
def test_03_conditional_routing(prompt, expected):
    mod = load_example("03_conditional_routing/routing.py")
    result = mod.graph.invoke(
        {"messages": [HumanMessage(prompt)], "route": ""}
    )
    assert result["route"] == expected
    assert result["messages"][-1].content.strip()


# ---------- 04 — tool-calling ReAct ----------------------------------------

@requires_model("llama3.2")
def test_04_react_calls_calculator():
    mod = load_example("04_tool_calling_react/react_agent.py")
    result = mod.agent.invoke({"messages": [HumanMessage("What is 17 * 23?")]})
    # Look for a tool call to 'calculator' somewhere in the message trace.
    tool_calls = [
        tc for m in result["messages"] for tc in getattr(m, "tool_calls", []) or []
    ]
    assert any(tc["name"] == "calculator" for tc in tool_calls), \
        f"expected calculator tool call, got {tool_calls!r}"
    # Final answer should mention 391.
    final = result["messages"][-1].content
    assert "391" in final, f"expected 391 in {final!r}"


# ---------- 05 — memory / checkpointer -------------------------------------

@requires_model("gemma4")
def test_05_memory_remembers_across_turns():
    mod = load_example("05_memory_checkpointer/memory.py")
    cfg = {"configurable": {"thread_id": "test-thread-1"}}

    mod.graph.invoke(
        {"messages": [HumanMessage("My name is Bartholomew. Just acknowledge.")]},
        config=cfg,
    )
    second = mod.graph.invoke(
        {"messages": [HumanMessage("What's my name? One word only.")]},
        config=cfg,
    )
    # The checkpointer should have replayed turn 1 so the bot can answer.
    assert "bartholomew" in second["messages"][-1].content.lower()


# ---------- 06 — structured output -----------------------------------------

@requires_model("llama3.2")
def test_06_structured_output():
    mod = load_example("06_structured_output/structured.py")
    text = "Alice is a 34-year-old veterinarian who loves rock climbing and pottery."
    result = mod.graph.invoke({"text": text, "person": None})
    p = result["person"]
    assert isinstance(p, mod.Person)
    assert "alice" in p.name.lower()
    # age and occupation should be populated for this input; allow some slack
    assert p.age == 34 or p.age is None  # small models occasionally miss age
    if p.occupation:
        assert "vet" in p.occupation.lower()


# ---------- 07 — human in the loop -----------------------------------------

@requires_model("gemma4")
@pytest.mark.parametrize("decision,expect_sent", [("yes", True), ("no", False)])
def test_07_human_in_the_loop(decision, expect_sent):
    mod = load_example("07_human_in_the_loop/hitl.py")
    cfg = {"configurable": {"thread_id": f"hitl-{decision}"}}
    first = mod.graph.invoke(
        {
            "messages": [HumanMessage("Tell the landlord the heater is broken.")],
            "draft": "",
            "sent": False,
        },
        config=cfg,
    )
    # Should be interrupted before send.
    interrupts = first.get("__interrupt__")
    assert interrupts, "graph should have paused at interrupt()"
    payload = interrupts[0].value
    assert "draft" in payload and payload["draft"].strip()

    final = mod.graph.invoke(Command(resume=decision), config=cfg)
    assert final["sent"] is expect_sent


# ---------- 08 — multi-agent supervisor ------------------------------------

@requires_model("llama3.2")
def test_08_supervisor_terminates():
    mod = load_example("08_multi_agent_supervisor/supervisor.py")
    result = mod.graph.invoke(
        {
            "messages": [HumanMessage("Why is the sky blue? One short paragraph.")],
            "next": "",
            "turns": 0,
        },
        config={"recursion_limit": 12},
    )
    # The graph should terminate (turns >= MAX_TURNS forces FINISH).
    assert result["next"] == "FINISH"
    assert result["turns"] >= 1
    # At least one worker message was added.
    ai_msgs = [m for m in result["messages"] if isinstance(m, AIMessage)]
    assert ai_msgs, "expected at least one worker response"


# ---------- 09 — plan and execute ------------------------------------------

@requires_model("llama3.2")
@pytest.mark.timeout(1200)   # plan-and-execute can make 5-10 LLM calls
def test_09_plan_and_execute_produces_steps():
    mod = load_example("09_plan_and_execute/plan_execute.py")
    result = mod.graph.invoke(
        {
            "task": "Say 'hello world'. That's the entire task.",
            "plan": [],
            "past_steps": [],
            "answer": "",
        },
        config={"recursion_limit": 30},
    )
    # Either the answer was produced or we ran out of steps cleanly.
    assert result["past_steps"], "expected at least one executed step"
    # Each past step is a (step_text, result_text) tuple.
    for step, res in result["past_steps"]:
        assert step and res


# ---------- 10 — RAG -------------------------------------------------------

@requires_model("gemma4")
@requires_model("nomic-embed-text")
def test_10_rag_retrieves_correct_doc():
    mod = load_example("10_rag_agent/rag.py")
    result = mod.graph.invoke(
        {"question": "Which animal can regenerate its limbs?", "docs": [], "answer": ""}
    )
    sources = [d.metadata["source"] for d in result["docs"]]
    assert "axolotl" in sources, f"expected axolotl retrieved, got {sources}"
    assert "axolotl" in result["answer"].lower()


@requires_model("gemma4")
@requires_model("nomic-embed-text")
def test_10_rag_refuses_outside_context():
    mod = load_example("10_rag_agent/rag.py")
    result = mod.graph.invoke(
        {"question": "Who painted the Mona Lisa?", "docs": [], "answer": ""}
    )
    answer = result["answer"].lower()
    # The prompt instructs the model to say it doesn't know when context lacks the answer.
    refusal_signals = ["don't know", "do not know", "not in", "no information", "cannot"]
    assert any(s in answer for s in refusal_signals), f"expected refusal, got {answer!r}"


# ---------- 11 — reflection loop -------------------------------------------

@requires_model("gemma4")
@requires_model("llama3.2")
def test_11_reflection_terminates():
    mod = load_example("11_reflection_loop/reflection.py")
    result = mod.graph.invoke(
        {
            "task": "Write a two-sentence summary of why exercise is healthy.",
            "draft": "",
            "critique": "",
            "approved": False,
            "iteration": 0,
        }
    )
    assert result["draft"].strip()
    assert result["iteration"] >= 1
    # Terminated either by approval or by hitting MAX_ITERATIONS.
    assert result["approved"] or result["iteration"] >= mod.MAX_ITERATIONS


# ---------- 12 — subgraphs -------------------------------------------------

@requires_model("gemma4")
def test_12_subgraph_runs_and_publishes():
    mod = load_example("12_subgraphs/subgraphs.py")
    result = mod.graph.invoke(
        {"topic": "the history of pizza", "text": "", "summary": "", "published": ""}
    )
    assert result["text"].strip(), "parent fetch should produce article text"
    assert result["summary"].strip(), "subgraph should produce a summary"
    assert result["published"].startswith("=== the history of pizza ===")
    # The subgraph's TL;DR prefix should appear in the summary.
    assert "TL;DR" in result["summary"]
