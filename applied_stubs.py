"""Stubbed data sources for the applied-domain examples (13–30).

These let the agents call realistic-looking 'tools' that return
plausible-but-fake data, so every example runs end-to-end without
requiring Home Assistant, Gmail, GitHub, AWS, etc. In a real
deployment you would replace each function body with a real API call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any


# ---------- smart home --------------------------------------------------

def home_state() -> dict[str, Any]:
    """Snapshot of the house: temps, occupancy, devices."""
    return {
        "indoor_temp_c": 27.4,
        "outdoor_temp_c": 31.2,
        "humidity_pct": 58,
        "occupancy": {"living_room": True, "bedroom": False, "garage": False},
        "blinds": {"south_living": "open", "west_bedroom": "closed"},
        "ac": {"living_room": "off", "bedroom": "off"},
        "oven": "off",
        "garage_door": "closed",
        "front_door_lock": "locked",
        "security_armed": False,
        "pets_home": True,
        "solar_kw": 4.2,
        "battery_pct": 78,
    }


def weather_forecast() -> list[dict[str, Any]]:
    """Next 6 hourly forecast slots."""
    base = datetime.now().replace(minute=0, second=0, microsecond=0)
    return [
        {"hour": (base + timedelta(hours=i)).isoformat(),
         "temp_c": 31 - i * 0.6,
         "cloud_pct": 10 + i * 5,
         "rain_mm": 0.0 if i < 4 else 1.2}
        for i in range(6)
    ]


def energy_prices() -> list[dict[str, Any]]:
    """Hourly electricity tariff for the next 12 hours, cents/kWh."""
    base = datetime.now().replace(minute=0, second=0, microsecond=0)
    prices = [22, 21, 18, 16, 14, 12, 11, 10, 13, 19, 28, 34]
    return [
        {"hour": (base + timedelta(hours=i)).isoformat(), "cents_per_kwh": p}
        for i, p in enumerate(prices)
    ]


@dataclass
class HomeAction:
    name: str
    args: dict
    executed: bool = False


_HOME_LOG: list[HomeAction] = []


def hass_call_service(service: str, **args) -> str:
    """Pretend to call a Home Assistant service. Records the call."""
    _HOME_LOG.append(HomeAction(name=service, args=args, executed=True))
    return f"OK: called {service} with {args}"


def home_action_log() -> list[HomeAction]:
    """Inspect what services have been called this run."""
    return list(_HOME_LOG)


def reset_home_log() -> None:
    _HOME_LOG.clear()


# ---------- security / cameras -----------------------------------------

def known_phones_home() -> list[str]:
    return ["Alice's iPhone"]   # one resident at home


def camera_snapshot(camera_id: str) -> dict[str, Any]:
    """Pretend to grab a snapshot + run object detection."""
    snapshots = {
        "front_door": {"persons": 0, "vehicles": 0, "confidence": 0.0},
        "driveway": {"persons": 1, "vehicles": 1, "confidence": 0.92},
        "back_yard": {"persons": 0, "vehicles": 0, "confidence": 0.0},
    }
    return snapshots.get(camera_id, {"persons": 0, "vehicles": 0, "confidence": 0.0})


def motion_event(zone: str, when: str) -> dict[str, Any]:
    return {"zone": zone, "when": when, "duration_s": 12}


# ---------- calendar / email -------------------------------------------

def calendar_today() -> list[dict[str, Any]]:
    today = datetime.now().date().isoformat()
    return [
        {"id": "evt1", "title": "Standup", "start": f"{today}T09:30:00", "end": f"{today}T09:45:00"},
        {"id": "evt2", "title": "Cleaner: Sara", "start": f"{today}T14:00:00", "end": f"{today}T16:00:00"},
        {"id": "evt3", "title": "Dinner reservation", "start": f"{today}T19:00:00", "end": f"{today}T20:30:00"},
    ]


def inbox() -> list[dict[str, Any]]:
    return [
        {"id": "m1", "from": "boss@corp.com",
         "subject": "URGENT: board deck draft",
         "body": "Need the draft slides by EOD. Can you send what you have?"},
        {"id": "m2", "from": "newsletter@mediumweekly.com",
         "subject": "Top 10 articles this week",
         "body": "Here are the most-clicked stories..."},
        {"id": "m3", "from": "landlord@apt.com",
         "subject": "Boiler inspection Tuesday",
         "body": "The plumber will be by Tuesday 10am-noon to check the boiler."},
        {"id": "m4", "from": "alerts@bank.com",
         "subject": "Unusual sign-in attempt",
         "body": "A new device tried to sign in to your account from Lagos."},
    ]


_SENT_EMAILS: list[dict[str, Any]] = []


def send_email(to: str, subject: str, body: str) -> str:
    _SENT_EMAILS.append({"to": to, "subject": subject, "body": body})
    return f"OK: queued to {to}"


def sent_emails() -> list[dict[str, Any]]:
    return list(_SENT_EMAILS)


def reset_sent_emails() -> None:
    _SENT_EMAILS.clear()


# ---------- networking / devops ----------------------------------------

def ping(host: str) -> dict[str, Any]:
    rtts = {"8.8.8.8": 12.4, "1.1.1.1": 14.1, "router.local": 1.8, "isp-gw": 45.0}
    return {"host": host, "ms": rtts.get(host, 250.0), "loss_pct": 0 if host in rtts else 100}


def network_status() -> dict[str, Any]:
    return {
        "wan_link": "up",
        "wan_down_mbps": 38.0,    # below normal
        "wan_up_mbps": 5.0,
        "wifi_clients": 14,
        "errors_last_min": 47,
    }


def isp_status_page() -> str:
    return "ISP status: regional fibre cut affecting metro area, ETA 90 minutes."


def reboot_router() -> str:
    return "router reboot scheduled in 30s"


def fetch_logs(service: str, lines: int = 50) -> list[str]:
    samples = {
        "api": ["INFO request /v1/x 200 12ms", "INFO request /v1/y 200 18ms",
                "ERROR upstream timeout after 30s", "WARN circuit breaker open"],
        "db":  ["INFO checkpoint complete", "WARN slow query 12.3s",
                "ERROR connection pool exhausted"],
        "router": ["INFO dhcp lease renewed", "WARN packet loss on wan0",
                   "ERROR ppp link reset"],
    }
    return samples.get(service, ["INFO no events"])[:lines]


def system_metrics() -> dict[str, Any]:
    return {"cpu_pct": 87, "mem_pct": 64, "disk_pct": 41, "load_1m": 4.3}


# ---------- iot --------------------------------------------------------

def sensor_readings(sensor_id: str) -> list[float]:
    if sensor_id == "press_03":   # an anomaly
        return [101.2, 101.5, 101.4, 138.7, 142.0, 145.1]
    return [22.1, 22.0, 22.2, 22.0, 21.9, 22.0]


def sensor_thresholds(sensor_id: str) -> dict[str, float]:
    return {"press_03": {"max": 110.0, "min": 95.0}}.get(sensor_id, {"max": 30.0, "min": 18.0})


def open_maintenance_ticket(asset: str, summary: str) -> str:
    return f"MAINT-{abs(hash(asset)) % 9999}: opened — {summary}"


# ---------- research ---------------------------------------------------

def search_papers(query: str) -> list[dict[str, Any]]:
    return [
        {"title": "Sparse Attention with Mixture-of-Experts", "year": 2024,
         "abstract": "We propose SAM-MoE, a routing scheme that combines top-k sparse attention with experts.",
         "url": "https://example/arxiv/2401.0001"},
        {"title": "Long-context retrieval via hierarchical memory", "year": 2023,
         "abstract": "HMR splits context into chunks and routes via a learned retriever.",
         "url": "https://example/arxiv/2310.0042"},
        {"title": "On hallucinations in retrieval-augmented LLMs", "year": 2024,
         "abstract": "We characterize failure modes when retrieved context contradicts model priors.",
         "url": "https://example/arxiv/2402.0099"},
    ]


# ---------- code review ------------------------------------------------

def pr_changed_files() -> list[dict[str, Any]]:
    return [
        {"path": "src/auth/login.py", "added": 24, "removed": 8,
         "diff": "+def login(user, pw):\n+    if pw == user.pw:  # plaintext compare!\n+        return token()\n"},
        {"path": "tests/test_login.py", "added": 12, "removed": 0,
         "diff": "+def test_login_ok():\n+    assert login('a','b')\n"},
        {"path": "README.md", "added": 2, "removed": 0,
         "diff": "+New login endpoint\n"},
    ]


def run_linter(path: str) -> list[str]:
    if path.endswith(".py"):
        return ["W: function 'login' has cyclomatic complexity 3 (ok)"]
    return []


# ---------- support tickets -------------------------------------------

def get_ticket(ticket_id: str) -> dict[str, Any]:
    return {
        "id": ticket_id,
        "customer": "acme-corp",
        "tier": "enterprise",
        "subject": "Cannot export invoices to CSV",
        "body": "Hi, when I click Export I get a 500 error. Browser is Firefox 122 on macOS. "
                "It worked yesterday.",
    }


def account_info(customer: str) -> dict[str, Any]:
    return {"customer": customer, "tier": "enterprise", "open_tickets": 2,
            "csm": "jane@yourco.com"}


def kb_search(query: str) -> list[dict[str, Any]]:
    return [
        {"title": "Troubleshooting CSV export failures",
         "snippet": "If Export returns 500, check the date-range filter; ranges over 90 days time out.",
         "url": "https://kb/csv-export"},
        {"title": "Known Firefox upload issues",
         "snippet": "Firefox 122+ blocks credentialed cross-origin uploads by default.",
         "url": "https://kb/firefox-uploads"},
    ]


# ---------- data analysis ---------------------------------------------

def load_dataset(name: str) -> list[dict[str, Any]]:
    return [
        {"ts": "2026-05-10", "orders": 412, "revenue": 18430},
        {"ts": "2026-05-11", "orders": 398, "revenue": 17820},
        {"ts": "2026-05-12", "orders": 405, "revenue": 18100},
        {"ts": "2026-05-13", "orders": 88, "revenue": 3950},      # anomaly
        {"ts": "2026-05-14", "orders": 421, "revenue": 18910},
        {"ts": "2026-05-15", "orders": 415, "revenue": 18720},
    ]


def export_report(title: str, content: str) -> str:
    return f"OK: exported '{title}' ({len(content)} chars)"
