"""10 — Retrieval-Augmented Generation (RAG).

A tiny in-memory vector store holds a handful of hardcoded documents.
On each query, we embed the question, retrieve the top-k closest
chunks, stuff them into the prompt, and answer.

This is the simplest end-to-end RAG: embed → retrieve → stuff → answer.
Requires ollama pull nomic-embed-text on the Ollama server.
Run from the crash-course root:  python 10_rag_agent/rag.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.graph import StateGraph, START, END

from config import get_chat_model, get_embeddings


KNOWLEDGE_BASE = [
    Document(
        page_content=(
            "The capybara is the world's largest rodent, native to South America. "
            "Adults weigh 35 to 66 kg and live in groups of 10 to 20 individuals "
            "near rivers, lakes, and swamps."
        ),
        metadata={"source": "capybara"},
    ),
    Document(
        page_content=(
            "The axolotl is a neotenic salamander from Mexico. It retains its "
            "larval features for life — external gills and a fully aquatic "
            "lifestyle. It can regenerate limbs, parts of its heart, and brain."
        ),
        metadata={"source": "axolotl"},
    ),
    Document(
        page_content=(
            "Pangolins are the only mammals covered in scales. There are eight "
            "species, four in Asia and four in Africa. They eat ants and termites "
            "with a sticky tongue that can be longer than their body."
        ),
        metadata={"source": "pangolin"},
    ),
    Document(
        page_content=(
            "The tardigrade, or water bear, is a microscopic animal famed for "
            "extreme resilience. It can survive vacuum, radiation, dehydration, "
            "and temperatures from -272°C to over 150°C by entering cryptobiosis."
        ),
        metadata={"source": "tardigrade"},
    ),
    Document(
        page_content=(
            "The mantis shrimp has the most complex eyes in the animal kingdom, "
            "with 12 to 16 photoreceptor types (humans have 3). Its raptorial "
            "claws strike with the acceleration of a .22 caliber bullet."
        ),
        metadata={"source": "mantis shrimp"},
    ),
]


embeddings = get_embeddings()
vectorstore = InMemoryVectorStore.from_documents(KNOWLEDGE_BASE, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = get_chat_model()


class State(TypedDict):
    question: str
    docs: list[Document]
    answer: str


def retrieve(state: State) -> State:
    return {"docs": retriever.invoke(state["question"])}


def generate(state: State) -> State:
    context = "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in state["docs"])
    sys_msg = SystemMessage(
        "Answer the user's question using ONLY the context below. "
        "If the context does not contain the answer, say you don't know. "
        "Cite the [source] tag for any fact you use.\n\n"
        f"Context:\n{context}"
    )
    return {"answer": llm.invoke([sys_msg, HumanMessage(state["question"])]).content}


builder = StateGraph(State)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
graph = builder.compile()


if __name__ == "__main__":
    while True:
        user_input = input("\nAsk about the animals: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        result = graph.invoke({"question": user_input, "docs": [], "answer": ""})
        print("\n[retrieved]")
        for d in result["docs"]:
            print(f"  - {d.metadata['source']}")
        print(f"\n[answer]\n{result['answer']}")
