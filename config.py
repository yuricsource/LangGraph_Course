"""Shared Ollama configuration for the crash course.

Every example imports its model from here, so changing the server URL
or model name is a one-line edit (or set the matching env var).
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# Examples live in subfolders; make `from config import ...` work when
# scripts are launched directly (e.g. `python 01_basic_chatbot/chatbot.py`).
_ROOT = str(Path(__file__).parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://192.168.1.133:11434")
OLLAMA_CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "gemma4:latest")
OLLAMA_TOOL_MODEL = os.environ.get("OLLAMA_TOOL_MODEL", "llama3.2:3b")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


# Tell Ollama to keep the model resident in RAM between requests. Cold loads
# of an 8B model can take 30+ seconds; this keeps subsequent calls snappy.
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "10m")


def get_chat_model(temperature: float = 0.0, **kwargs):
    """Plain chat model. Safe for any text-in/text-out example."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=OLLAMA_CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        keep_alive=OLLAMA_KEEP_ALIVE,
        **kwargs,
    )


def get_tool_model(temperature: float = 0.0, **kwargs):
    """Tool-calling-capable model. Use for ReAct, supervisor, plan-execute,
    and ANY example using `with_structured_output` — gemma4 doesn't reliably
    return JSON.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=OLLAMA_TOOL_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        keep_alive=OLLAMA_KEEP_ALIVE,
        **kwargs,
    )


def get_embeddings(**kwargs):
    """Ollama embeddings. Used by the RAG example."""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
        **kwargs,
    )


def ollama_at(base_url: str, model: str, temperature: float = 0.0, **kwargs):
    """ChatOllama pointed at an arbitrary host. Used by the distributed
    examples (31–34) where different nodes live on different machines.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        keep_alive=OLLAMA_KEEP_ALIVE,
        **kwargs,
    )
