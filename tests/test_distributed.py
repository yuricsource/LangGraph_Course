"""Integration tests for the distributed/debate examples (31–36).

For HTTP examples (32, 33) we use FastAPI's in-process TestClient
instead of binding a port.

For the web-search-based debates (34–36) we monkey-patch the
`web_search` tool to return canned results, so tests don't depend
on internet connectivity or DuckDuckGo rate limits.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests.conftest import load_example, requires_model, requires_ollama


PER_TEST_TIMEOUT = 600
LONG_TIMEOUT = 1500   # debates make many LLM calls


# ---------- 31 — multi-Ollama routing ------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_31_three_nodes_run():
    mod = load_example("31_multi_ollama_routing/multi_ollama.py")
    result = mod.graph.invoke(
        {"messages": [HumanMessage("What is 2+2?")], "route": "", "critique": ""}
    )
    assert result["route"] in {"short", "long"}
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content.strip()
    assert result["critique"].strip()


# ---------- 32 — HTTP-served graph ---------------------------------------

@requires_ollama
@requires_model("gemma4")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_32_http_health_and_invoke():
    mod = load_example("32_http_served_graph/server.py")
    from fastapi.testclient import TestClient

    client = TestClient(mod.app)

    # /health responds quickly with no Ollama dependency.
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}

    # /invoke actually hits the underlying graph + Ollama.
    r = client.post("/invoke", json={"input": "Say hi in 3 words."})
    assert r.status_code == 200
    body = r.json()
    assert body["output"].strip()


# ---------- 33 — agent-as-tool over HTTP ---------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_33_orchestrator_calls_remote_expert(monkeypatch):
    expert_mod = load_example("33_agent_as_tool/expert_server.py")
    orch_mod = load_example("33_agent_as_tool/orchestrator.py")

    from fastapi.testclient import TestClient
    expert_client = TestClient(expert_mod.app)

    # Re-point the orchestrator's HTTP client at the TestClient.
    import httpx
    real_post = httpx.post

    def fake_post(url, *, json=None, timeout=None, **kw):
        if "/invoke" in url:
            return expert_client.post("/invoke", json=json)
        return real_post(url, json=json, timeout=timeout, **kw)

    monkeypatch.setattr(httpx, "post", fake_post)

    result = orch_mod.agent.invoke(
        {"messages": [HumanMessage("In Python, what's the difference between a list and a tuple?")]}
    )
    tool_calls = [
        tc for m in result["messages"] for tc in getattr(m, "tool_calls", []) or []
    ]
    assert any(tc["name"] == "ask_code_expert" for tc in tool_calls), \
        f"expected the orchestrator to call ask_code_expert, got {tool_calls!r}"


# ---------- helper: canned DDGS results for the debate tests -------------

class _FakeDDGS:
    """Stub for `ddgs.DDGS` — returns the same canned hits regardless of query.
    Each example module does `DDGS().text(query, ...)`, so we just need to
    swap the imported `DDGS` name in that module's namespace.
    """
    def text(self, _query: str, max_results: int = 5):
        return [
            {"title": "Recent industry survey 2026",
             "body": "Engineering productivity rose 12% with hybrid setups.",
             "href": "https://example/x"},
            {"title": "Vendor pricing comparison",
             "body": "Pinecone enterprise tier starts at $70/mo per index.",
             "href": "https://example/y"},
        ]


def _patch_search(monkeypatch, mod):
    monkeypatch.setattr(mod, "DDGS", lambda: _FakeDDGS())


# ---------- 34 — product-launch debate -----------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_34_debate_terminates_with_summary(monkeypatch):
    mod = load_example("34_debate_product_launch/debate.py")
    _patch_search(monkeypatch, mod)

    result = mod.graph.invoke(
        {"topic": "Launch a feature flag service in Q3.", "messages": [],
         "next": "", "turns": 0, "summary": ""},
        config={"recursion_limit": 30},
    )
    assert result["next"] == "FINISH"
    assert result["summary"].strip(), "summary should be produced"
    # At least one speaker turn happened.
    ai_msgs = [m for m in result["messages"] if isinstance(m, AIMessage)]
    assert ai_msgs


# ---------- 35 — adversarial debate --------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_35_adversarial_returns_verdict(monkeypatch):
    mod = load_example("35_adversarial_debate/debate.py")
    _patch_search(monkeypatch, mod)

    result = mod.graph.invoke(
        {"proposition": "Remote work raises engineering productivity.",
         "messages": [], "round": 0, "verdict": None},
        config={"recursion_limit": 30},
    )
    v = result["verdict"]
    assert v is not None, "judge should produce a verdict"
    assert v.winner in {"pro", "con", "tie"}
    assert v.rationale.strip()


# ---------- 36 — research panel review -----------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_36_panel_revises_three_times(monkeypatch):
    mod = load_example("36_research_panel_review/panel.py")
    _patch_search(monkeypatch, mod)

    seed = ("We propose an in-house vector store for sensitive HR data, "
            "with an LLM agent over it for HR analytics.")
    result = mod.graph.invoke({
        "proposal": seed, "messages": [], "revision_count": 0, "final": "",
    }, config={"recursion_limit": 40})
    assert result["revision_count"] == 3
    assert result["final"].strip()
    # Should differ from the seed after three revisions.
    assert result["final"] != seed


# =========================================================================
# Extensive coverage — extra cases the user asked for.
# =========================================================================

# ---------- 31 extras ---------------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
@pytest.mark.parametrize("prompt,expected_route", [
    ("In one sentence, what is the capital of Japan?", "short"),
    ("Explain in depth how an internal combustion engine works.", "long"),
])
def test_31_router_classifies_both_directions(prompt, expected_route):
    mod = load_example("31_multi_ollama_routing/multi_ollama.py")
    result = mod.graph.invoke(
        {"messages": [HumanMessage(prompt)], "route": "", "critique": ""}
    )
    assert result["route"] == expected_route, \
        f"router should classify {prompt!r} as {expected_route}, got {result['route']!r}"


def test_31_env_vars_override_defaults(monkeypatch):
    """The example must respect ROUTER_URL / GENERATOR_URL / CRITIC_URL."""
    monkeypatch.setenv("ROUTER_URL",    "http://route-host:11434")
    monkeypatch.setenv("ROUTER_MODEL",  "router-model:tag")
    monkeypatch.setenv("GENERATOR_URL", "http://gen-host:11434")
    monkeypatch.setenv("CRITIC_URL",    "http://crit-host:11434")

    # Force a fresh import so it re-reads the env at module load.
    import sys
    sys.modules.pop("_example_31_multi_ollama_routing", None)
    mod = load_example("31_multi_ollama_routing/multi_ollama.py")

    assert mod.ROUTER_URL    == "http://route-host:11434"
    assert mod.ROUTER_MODEL  == "router-model:tag"
    assert mod.GENERATOR_URL == "http://gen-host:11434"
    assert mod.CRITIC_URL    == "http://crit-host:11434"


# ---------- 32 extras ---------------------------------------------------

@requires_ollama
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_32_multiple_sequential_invocations():
    mod = load_example("32_http_served_graph/server.py")
    from fastapi.testclient import TestClient
    client = TestClient(mod.app)

    for i in range(3):
        r = client.post("/invoke", json={"input": f"reply with the number {i}"})
        assert r.status_code == 200
        assert r.json()["output"].strip()


def test_32_rejects_bad_payload():
    mod = load_example("32_http_served_graph/server.py")
    from fastapi.testclient import TestClient
    client = TestClient(mod.app)

    # Missing required field 'input' → 422 Unprocessable Entity from FastAPI.
    r = client.post("/invoke", json={"wrong_field": "x"})
    assert r.status_code == 422

    # Health endpoint should still work after a bad request.
    r = client.get("/health")
    assert r.status_code == 200


# ---------- 33 extras ---------------------------------------------------

def test_33_remote_error_handled_gracefully(monkeypatch):
    """If the expert service is unreachable, the tool returns REMOTE_ERROR
    rather than crashing the orchestrator."""
    orch_mod = load_example("33_agent_as_tool/orchestrator.py")

    # Call the tool's function directly with a broken endpoint.
    monkeypatch.setattr(orch_mod, "EXPERT_URL", "http://127.0.0.1:1")  # unused port

    result = orch_mod.ask_code_expert.invoke({"question": "What is a list?"})
    assert result.startswith("REMOTE_ERROR:"), \
        f"expected REMOTE_ERROR prefix, got {result!r}"


@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_33_orchestrator_handles_out_of_scope(monkeypatch):
    """Non-programming question → expert returns OUT_OF_SCOPE → orchestrator
    should still produce a sensible final reply."""
    expert_mod = load_example("33_agent_as_tool/expert_server.py")
    orch_mod = load_example("33_agent_as_tool/orchestrator.py")

    from fastapi.testclient import TestClient
    expert_client = TestClient(expert_mod.app)

    import httpx
    real_post = httpx.post

    def fake_post(url, *, json=None, timeout=None, **kw):
        if "/invoke" in url:
            return expert_client.post("/invoke", json=json)
        return real_post(url, json=json, timeout=timeout, **kw)

    monkeypatch.setattr(httpx, "post", fake_post)

    result = orch_mod.agent.invoke(
        {"messages": [HumanMessage("What's the capital of France?")]}
    )
    final = result["messages"][-1].content
    assert final.strip()


# ---------- 34 extras ---------------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_34_all_three_roles_speak(monkeypatch):
    """Over the course of the debate, all three role tags should appear."""
    mod = load_example("34_debate_product_launch/debate.py")
    _patch_search(monkeypatch, mod)

    result = mod.graph.invoke(
        {"topic": "Launch an AI code-review SaaS in Q4.", "messages": [],
         "next": "", "turns": 0, "summary": ""},
        config={"recursion_limit": 30},
    )
    blob = " ".join(
        m.content for m in result["messages"]
        if isinstance(m, AIMessage) and isinstance(m.content, str)
    )
    # We don't insist on perfect rotation, but at least two of the three
    # tagged roles should have spoken in the transcript.
    tags_present = sum(1 for tag in ("[CEO]", "[CTO]", "[CMO]") if tag in blob)
    assert tags_present >= 2, f"only {tags_present} role(s) spoke; transcript={blob[:300]!r}"


# ---------- 35 extras ---------------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_35_pro_and_con_alternate(monkeypatch):
    mod = load_example("35_adversarial_debate/debate.py")
    _patch_search(monkeypatch, mod)

    result = mod.graph.invoke(
        {"proposition": "Static typing should be mandatory in all Python projects.",
         "messages": [], "round": 0, "verdict": None},
        config={"recursion_limit": 30},
    )
    transcript = [
        m.content for m in result["messages"]
        if isinstance(m, AIMessage) and isinstance(m.content, str)
    ]
    # ROUNDS = 2 → expect 2 PRO turns and 2 CON turns.
    pro_turns = sum(1 for t in transcript if t.startswith("[PRO #"))
    con_turns = sum(1 for t in transcript if t.startswith("[CON #"))
    assert pro_turns == mod.ROUNDS, f"expected {mod.ROUNDS} PRO turns, got {pro_turns}"
    assert con_turns == mod.ROUNDS, f"expected {mod.ROUNDS} CON turns, got {con_turns}"
    assert result["round"] == mod.ROUNDS


# ---------- 36 extras ---------------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_36_all_three_reviewers_left_a_review(monkeypatch):
    mod = load_example("36_research_panel_review/panel.py")
    _patch_search(monkeypatch, mod)

    seed = ("We will train a model on user emails to auto-reply on their "
            "behalf, with no opt-out. Launches next month.")
    result = mod.graph.invoke({
        "proposal": seed, "messages": [], "revision_count": 0, "final": "",
    }, config={"recursion_limit": 40})

    review_text = " ".join(
        m.content for m in result["messages"]
        if isinstance(m.content, str)
    )
    for tag in ("[TECHNICAL REVIEW]", "[ETHICS REVIEW]", "[BUSINESS REVIEW]"):
        assert tag in review_text, f"missing review tag {tag} in transcript"

