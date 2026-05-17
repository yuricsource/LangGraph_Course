# 10 — Retrieval-Augmented Generation (RAG)

## What it teaches

The simplest end-to-end RAG pipeline expressed as a LangGraph: embed
the user's question, retrieve the closest hardcoded documents from an
in-memory vector store, stuff them into the prompt, and answer.

## The graph

```
START → retrieve → generate → END
```

## How it works

1. **Knowledge base** — five hardcoded `Document` objects about
   unusual animals. In a real app you'd load these from PDFs, web
   pages, etc. (`rag.py:23`)
2. **Embeddings + vector store** — `OllamaEmbeddings('nomic-embed-text')`
   produces a vector per document. `InMemoryVectorStore.from_documents`
   stores them. `as_retriever(search_kwargs={"k": 2})` returns a
   retriever that hands back the 2 closest docs for any query.
   (`rag.py:65`)
3. **`retrieve` node** — embeds the question, finds top-k docs,
   writes them to `state["docs"]`. (`rag.py:79`)
4. **`generate` node** — formats the retrieved docs into a context
   block, instructs the LLM to use *only* that context and to cite
   sources, then writes the answer to `state["answer"]`. (`rag.py:83`)

## What's missing vs. production RAG

This is intentionally tiny. A real RAG stack adds:

- **Chunking** — split long docs into 500-1000 token chunks.
- **Better embeddings** — `bge-large` or domain-specific embedders.
- **Hybrid search** — combine BM25 keyword + vector similarity.
- **Re-ranking** — cross-encoder re-score the top-N before stuffing.
- **Citations** — track which chunk supported which sentence.
- **Persistent store** — FAISS, Chroma, pgvector, Pinecone, …

The graph shape is the same; you just swap the retriever.

## LangGraph concepts introduced

- Threading non-message data (`docs: list[Document]`) through state
- Using a graph node as a thin wrapper around a retriever / chain

## Required Ollama models

```bash
ollama pull nomic-embed-text     # embeddings
ollama pull gemma4               # generator (or your OLLAMA_CHAT_MODEL)
```

If `nomic-embed-text` isn't pulled, you'll see an HTTP 404 from the
Ollama server when the script tries to embed.

## Run it

```bash
.venv/bin/python 10_rag_agent/rag.py
```

## Try this

- `What's the largest rodent in the world?`        → retrieves capybara
- `Which animal can regenerate its limbs?`         → retrieves axolotl
- `What animal has scales but is a mammal?`        → retrieves pangolin
- `Which animal has the most complex eyes?`        → retrieves mantis shrimp
- `Who painted the Mona Lisa?`                     → context doesn't cover this; the bot should say it doesn't know

## What to read next

→ [`11_reflection_loop`](../11_reflection_loop/README.md) — let the agent critique its own work.
