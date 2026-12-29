"""FastAPI service for Highwatch AI RAG over Google Drive."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from groq import Groq
from pydantic import BaseModel

from connectors.gdrive import fetch_drive_documents, fetch_local_documents
from embedding.embedder import embed_query, embed_texts
from processing.parser import process_document
from search.store import VectorStore

load_dotenv()

app = FastAPI(
    title="Highwatch AI — Google Drive RAG",
    description="Sync Google Drive documents, index embeddings in FAISS, and answer grounded questions with sources.",
    version="1.0.0",
)

store = VectorStore(Path(os.getenv("INDEX_DIR", "data/index")))
_llm_client: Groq | None = None
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.25"))


class SyncRequest(BaseModel):
    folder_id: str | None = None
    local_dir: str | None = None


class AskRequest(BaseModel):
    query: str
    top_k: int = 5
    source: str | None = None


def _get_llm() -> Groq:
    global _llm_client
    if _llm_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment or .env")
        _llm_client = Groq(api_key=api_key)
    return _llm_client


def generate_grounded_answer(query: str, chunks: list[dict[str, Any]]) -> str:
    context_blocks = [
        f"[Source: {c['file_name']}]\n{c['chunk_text']}"
        for c in chunks
    ]
    context = "\n\n---\n\n".join(context_blocks)

    resp = _get_llm().chat.completions.create(
        model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise enterprise knowledge assistant. "
                    "Answer the user's question using ONLY the provided document excerpts. "
                    "Be concise, factual, and cite specific figures/rules when present. "
                    "If the answer is not in the provided documents, reply clearly: "
                    "'I could not find this information in the synced documents.'"
                ),
            },
            {
                "role": "user",
                "content": f"Documents:\n{context}\n\nQuestion: {query}",
            },
        ],
        temperature=0.1,
        max_tokens=400,
    )
    return resp.choices[0].message.content.strip()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "indexed_docs": len(store.docs),
        "total_chunks": len(store.chunks),
    }


@app.post("/sync-drive")
def sync_drive(req: SyncRequest | None = None) -> dict[str, Any]:
    req = req or SyncRequest()
    local_dir = req.local_dir or os.getenv("LOCAL_SYNC_DIR")

    try:
        if local_dir:
            docs = fetch_local_documents(Path(local_dir))
        else:
            docs = fetch_drive_documents(folder_id=req.folder_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    summary = store.sync_documents(docs, process_document, embed_texts)
    return {"status": "synced", **summary}


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if not store.chunks:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Call POST /sync-drive first.")

    q_vec = embed_query(query)
    hits = store.search(q_vec, top_k=req.top_k, source_filter=req.source)
    relevant = [h for h in hits if h["score"] >= MIN_SIMILARITY]

    if not relevant:
        return {
            "answer": "I could not find this information in the synced documents.",
            "sources": [],
        }

    try:
        answer = generate_grounded_answer(query, relevant)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {exc}") from exc

    if "could not find this information" in answer.lower():
        return {"answer": answer, "sources": []}

    sources = list(dict.fromkeys(h["file_name"] for h in relevant))
    return {
        "answer": answer,
        "sources": sources,
    }
