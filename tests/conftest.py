"""Pytest config + helpers for the crash-course test suite.

Tests are *integration* tests — they hit the real Ollama server. They
are skipped automatically if Ollama is unreachable so the suite can
still be collected on a machine without one.
"""
import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _ollama_reachable() -> bool:
    from config import OLLAMA_BASE_URL
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


_OLLAMA_OK = _ollama_reachable()

requires_ollama = pytest.mark.skipif(
    not _OLLAMA_OK,
    reason="Ollama server not reachable at OLLAMA_BASE_URL",
)


def _installed_models() -> set[str]:
    if not _OLLAMA_OK:
        return set()
    from config import OLLAMA_BASE_URL
    r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3.0)
    return {m["name"] for m in r.json().get("models", [])}


_MODELS = _installed_models()


def requires_model(name: str):
    """Skip the test if `name` (or `name:latest`) isn't installed."""
    have = name in _MODELS or f"{name}:latest" in _MODELS or any(
        m.split(":")[0] == name.split(":")[0] for m in _MODELS
    )
    return pytest.mark.skipif(
        not have,
        reason=f"Ollama model '{name}' not installed",
    )


def load_example(rel_path: str):
    """Import an example .py as a fresh module so its graph is built.

    Each script has a unique module name based on its folder so they
    don't clash in sys.modules.
    """
    path = ROOT / rel_path
    folder = path.parent.name
    mod_name = f"_example_{folder}"
    if mod_name in sys.modules:
        del sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod
