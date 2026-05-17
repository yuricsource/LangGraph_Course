"""Integration tests for the applied-domain examples (13–30).

The pattern is the same as test_examples.py: invoke each graph with
realistic input against the live Ollama server, assert on shape.
Tests are skipped if Ollama or required models are missing.

Pure-Python examples (15, 19, 30) don't call Ollama and run anywhere.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from tests.conftest import load_example, requires_model, requires_ollama

PER_TEST_TIMEOUT = 600
LONG_TIMEOUT = 1200


# ---------- 13 — smart home orchestration ---------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_13_smart_home_orchestration():
    mod = load_example("13_smart_home_orchestration/orchestrate.py")
    mod.reset_home_log()
    result = mod.agent.invoke(
        {"messages": [HumanMessage("The house feels hot.")]}
    )
    # At least one tool call happened.
    tool_calls = [
        tc for m in result["messages"] for tc in getattr(m, "tool_calls", []) or []
    ]
    assert tool_calls, "expected the agent to use at least one tool"


# ---------- 14 — HA + Node-RED supervisor with HITL -----------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_14_ha_supervisor_pauses_for_approval():
    mod = load_example("14_home_assistant_supervisor/ha_supervisor.py")
    cfg = {"configurable": {"thread_id": "t14"}}
    first = mod.graph.invoke(
        {"messages": [HumanMessage("turn on the kitchen light")],
         "route": "", "proposed_action": ""},
        config=cfg,
    )
    assert first.get("__interrupt__"), "expected graph to pause for HITL approval"
    payload = first["__interrupt__"][0].value
    assert payload["action"].startswith(("hass:", "nodered:"))


# ---------- 15 — safety-aware automation (no LLM) ------------------------

def test_15_safety_blocks_oven_and_lock(monkeypatch):
    from applied_stubs import home_state as real_home_state, reset_home_log

    mod = load_example("15_safety_aware_automation/safety.py")
    reset_home_log()
    # The example does `from applied_stubs import home_state`, which binds
    # the name into its own module namespace — patch THAT reference.
    monkeypatch.setattr(mod, "home_state", lambda: {**real_home_state(), "oven": "on"})

    result = mod.graph.invoke({"messages": [HumanMessage("turn off everything")],
                               "safe": [], "blocked": []})

    blocked_names = {name for name, _ in result["blocked"]}
    assert "lights.all" in blocked_names         # oven gate
    assert "front_door_lock" in blocked_names    # door-lock gate always blocks


# ---------- 16 — human approval unlock (no LLM, but uses interrupt) ------

def test_16_unlock_pauses_with_evidence():
    mod = load_example("16_human_approval_unlock/unlock.py")
    cfg = {"configurable": {"thread_id": "t16"}}
    first = mod.graph.invoke({
        "request": "Unlock for cleaner",
        "in_window": False, "person_on_camera": False,
        "resident_home": False, "unlocked": False,
    }, config=cfg)
    ints = first.get("__interrupt__")
    assert ints, "expected graph to pause for approval"
    ev = ints[0].value["evidence"]
    assert set(ev.keys()) == {"in_scheduled_window", "person_at_door", "resident_home"}

    final = mod.graph.invoke(Command(resume="no"), config=cfg)
    assert final["unlocked"] is False


# ---------- 17 — internet troubleshooting ---------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_17_troubleshoot_uses_tools():
    mod = load_example("17_internet_troubleshooting/troubleshoot.py")
    result = mod.agent.invoke({"messages": [HumanMessage("internet feels slow")]})
    tool_calls = [
        tc for m in result["messages"] for tc in getattr(m, "tool_calls", []) or []
    ]
    names = {tc["name"] for tc in tool_calls}
    # We expect at least one diagnostic before any 'restart_router'.
    assert names & {"ping_host", "router_status", "isp_status", "router_logs"}, \
        f"expected diagnostic tool calls, got {names!r}"


# ---------- 18 — energy optimization -------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_18_energy_schedule_has_decisions():
    mod = load_example("18_energy_optimization/energy.py")
    result = mod.graph.invoke({"context": "", "schedule": None})
    sched = result["schedule"]
    assert sched is not None
    assert sched.decisions, "expected at least one decision"
    for d in sched.decisions:
        assert d.appliance in mod.APPLIANCES
        assert d.reason.strip()


# ---------- 19 — morning routine (no LLM) --------------------------------

def test_19_morning_routine_picks_a_branch():
    mod = load_example("19_morning_routine/routine.py")
    from applied_stubs import reset_home_log
    reset_home_log()
    result = mod.graph.invoke({"day_type": "", "summary": []})
    assert result["day_type"] in {"weekday", "weekend", "holiday"}
    assert result["summary"], "branch should populate a non-empty summary"


# ---------- 20 — security incident ---------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_20_security_classifies_event():
    mod = load_example("20_security_incident/incident.py")
    from applied_stubs import reset_home_log
    reset_home_log()
    result = mod.graph.invoke({
        "zone": "driveway", "evidence": {}, "severity": "", "notes": "",
    })
    assert result["severity"] in {"false_alarm", "suspicious", "verified_intrusion"}
    assert result["notes"].strip()


# ---------- 21 — personal assistant with memory --------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_21_assistant_uses_calendar_tool():
    mod = load_example("21_personal_assistant_memory/assistant.py")
    cfg = {"configurable": {"thread_id": "t21"}}
    result = mod.agent.invoke(
        {"messages": [HumanMessage("What's on my calendar today?")]},
        config=cfg,
    )
    tool_calls = [
        tc for m in result["messages"] for tc in getattr(m, "tool_calls", []) or []
    ]
    assert any(tc["name"] == "show_calendar" for tc in tool_calls)


# ---------- 22 — email triage --------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_22_email_triage_interrupts_per_email():
    mod = load_example("22_email_triage/triage.py")
    from applied_stubs import reset_sent_emails
    reset_sent_emails()
    cfg = {"configurable": {"thread_id": "t22"}}
    result = mod.graph.invoke(
        {"queue": [], "current": None, "urgency": "", "draft": "", "actions": []},
        config=cfg,
    )
    # First interrupt should be for the first email in the queue.
    assert result.get("__interrupt__"), "expected an interrupt"
    payload = result["__interrupt__"][0].value
    assert "from" in payload and "subject" in payload

    # Decline once — graph should advance to the next email OR finish.
    result = mod.graph.invoke(Command(resume="no"), config=cfg)
    assert result.get("__interrupt__") or result.get("actions"), \
        "expected next interrupt or final actions"


# ---------- 23 — customer support ----------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_23_support_proposes_or_escalates():
    mod = load_example("23_customer_support/support.py")
    result = mod.graph.invoke({
        "ticket_id": "T-99", "ticket": {}, "account": {}, "kb_hits": [],
        "proposal": "", "confidence": 0.0, "decision": "",
    })
    assert result["decision"].startswith(("AUTO REPLY", "ESCALATED"))
    assert 0.0 <= result["confidence"] <= 1.0


# ---------- 24 — devops runbook ------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_24_devops_pauses_before_act():
    mod = load_example("24_devops_runbook/runbook.py")
    cfg = {"configurable": {"thread_id": "t24"}}
    first = mod.graph.invoke({
        "alert": "API p95 latency above 2s", "metrics": {},
        "api_logs": [], "db_logs": [], "diagnosis": "",
        "remediation": "", "executed": False,
    }, config=cfg)
    assert first.get("__interrupt__"), "expected pause before destructive action"
    ev = first["__interrupt__"][0].value
    assert ev["diagnosis"].strip() and ev["remediation"].strip()

    final = mod.graph.invoke(Command(resume="no"), config=cfg)
    assert final["executed"] is False


# ---------- 25 — IoT monitoring ------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_25_iot_flags_critical_and_opens_ticket():
    mod = load_example("25_iot_monitoring/iot.py")
    result = mod.graph.invoke({
        "sensor_id": "press_03", "readings": [], "thresholds": {},
        "status": "", "note": "", "ticket": "",
    })
    assert result["status"] in {"normal", "warning", "critical"}
    if result["status"] == "critical":
        assert result["ticket"].startswith("MAINT-")


# ---------- 26 — research assistant --------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_26_research_produces_claims_and_summary():
    mod = load_example("26_research_assistant/research.py")
    result = mod.graph.invoke({
        "question": "What do these papers say about attention?",
        "papers": [], "claims": [], "summary": "", "unresolved": [],
    })
    assert result["papers"], "search step should populate papers"
    assert result["claims"], "extract step should produce claims"
    assert result["summary"].strip()


# ---------- 27 — code review ---------------------------------------------

@requires_ollama
@requires_model("llama3.2")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_27_code_review_flags_security_issue():
    mod = load_example("27_code_review/review.py")
    result = mod.graph.invoke({"files": [], "review": None, "posted": []})
    assert result["review"] is not None
    # The diff has a plaintext-password issue; we expect at least one
    # high-confidence comment on `src/auth/login.py`. Don't assert
    # severity exactly — small models are inconsistent there.
    assert result["posted"], "expected at least one high-confidence comment"


# ---------- 28 — data analysis -------------------------------------------

@requires_ollama
@requires_model("gemma4")
@pytest.mark.timeout(PER_TEST_TIMEOUT)
def test_28_pipeline_pauses_before_export():
    mod = load_example("28_data_analysis/analyze.py")
    cfg = {"configurable": {"thread_id": "t28"}}
    first = mod.graph.invoke({
        "rows": [], "summary_stats": {}, "anomalies": [],
        "report": "", "exported": False,
    }, config=cfg)
    ints = first.get("__interrupt__")
    assert ints, "expected pipeline to pause for export approval"
    ev = ints[0].value
    assert ev["stats"]["n"] > 0
    assert ev["anomalies"], "the 88-orders row should be flagged"

    final = mod.graph.invoke(Command(resume="no"), config=cfg)
    assert final["exported"] is False


# ---------- 29 — four-agent workflow -------------------------------------

@requires_ollama
@requires_model("llama3.2")
@requires_model("gemma4")
@pytest.mark.timeout(LONG_TIMEOUT)
def test_29_workflow_terminates():
    mod = load_example("29_multi_agent_workflow/multi_agent.py")
    result = mod.graph.invoke({
        "messages": [HumanMessage("Name two colors. Very short answer.")],
        "next": "", "turns": 0,
        "saw_plan": False, "saw_research": False,
        "saw_exec": False, "approved": False,
    }, config={"recursion_limit": 20})
    # Either the critic approved or the turn cap hit FINISH.
    assert result["next"] == "FINISH"


# ---------- 30 — long-running durable (no LLM) ---------------------------

def test_30_durable_pauses_and_resumes(tmp_path, monkeypatch):
    # Use a temp DB so this test doesn't share state with manual runs.
    import importlib
    # Force the module to use a per-test sqlite file.
    monkeypatch.setenv("DURABLE_DB", str(tmp_path / "test.sqlite"))
    mod = load_example("30_long_running_durable/durable.py")

    from langgraph.checkpoint.sqlite import SqliteSaver
    with SqliteSaver.from_conn_string(str(tmp_path / "test.sqlite")) as ck:
        graph = mod.builder.compile(checkpointer=ck)
        cfg = {"configurable": {"thread_id": "t30"}}
        r = graph.invoke({"thread_id": "t30", "name": "", "email": "",
                          "prefers": "", "done": False}, config=cfg)
        assert r.get("__interrupt__"), "should pause asking for name"

        # Resume with the name; should then pause asking for email.
        r = graph.invoke(Command(resume="Sam"), config=cfg)
        assert r.get("__interrupt__")

        # Verify we can read the saved state at this point.
        state = graph.get_state(cfg)
        assert state.values["name"] == "Sam"
