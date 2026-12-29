"""FAISS vector store with metadata persistence and incremental sync."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class VectorStore:
    def __init__(self, index_dir: Path = Path("data/index")) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.index_dir / "store.json"
        self.emb_path = self.index_dir / "embeddings.npy"
        self.faiss_path = self.index_dir / "faiss.index"

        self.docs: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.index: Any = None
        self._load()

    def _load(self) -> None:
        if not self.meta_path.exists():
            return
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.docs = data.get("docs", {})
        self.chunks = data.get("chunks", [])
        if self.emb_path.exists() and self.chunks:
            self.embeddings = np.load(self.emb_path).astype(np.float32)
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        if len(self.chunks) == 0 or self.embeddings.size == 0:
            self.index = None
            return
        if faiss is not None:
            dim = self.embeddings.shape[1]
            idx = faiss.IndexFlatIP(dim)
            idx.add(self.embeddings)
            self.index = idx
        else:
            self.index = None

    def _save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(
            json.dumps({"docs": self.docs, "chunks": self.chunks}, indent=2),
            encoding="utf-8",
        )
        if len(self.chunks) > 0 and self.embeddings.size > 0:
            np.save(self.emb_path, self.embeddings)
            if faiss is not None and self.index is not None:
                faiss.write_index(self.index, str(self.faiss_path))
        else:
            for p in (self.emb_path, self.faiss_path):
                if p.exists():
                    p.unlink()

    def sync_documents(
        self,
        incoming_docs: list[dict[str, Any]],
        process_fn: Callable[[dict[str, Any]], list[dict[str, Any]]],
        embed_fn: Callable[[list[str]], np.ndarray],
    ) -> dict[str, Any]:
        """Incrementally sync documents: add new, update changed, remove deleted."""
        incoming_map = {d["doc_id"]: d for d in incoming_docs}
        existing_ids = set(self.docs.keys())
        incoming_ids = set(incoming_map.keys())

        deleted_ids = existing_ids - incoming_ids
        added, updated, unchanged, skipped = 0, 0, 0, 0
        to_process: list[dict[str, Any]] = []

        for doc_id, doc in incoming_map.items():
            prev = self.docs.get(doc_id)
            if prev is None:
                to_process.append(doc)
                added += 1
            elif prev.get("modified_time") != doc.get("modified_time") or prev.get("file_name") != doc.get("file_name"):
                to_process.append(doc)
                updated += 1
            else:
                unchanged += 1

        remove_ids = deleted_ids | {d["doc_id"] for d in to_process}

        if remove_ids and self.chunks:
            keep_indices = [i for i, c in enumerate(self.chunks) if c["doc_id"] not in remove_ids]
            self.chunks = [self.chunks[i] for i in keep_indices]
            if keep_indices and self.embeddings.size > 0:
                self.embeddings = self.embeddings[keep_indices]
            else:
                self.embeddings = np.empty((0, 0), dtype=np.float32)

        for doc_id in deleted_ids:
            self.docs.pop(doc_id, None)

        new_chunks: list[dict[str, Any]] = []
        for doc in to_process:
            doc_chunks = process_fn(doc)
            if not doc_chunks:
                skipped += 1
                self.docs[doc["doc_id"]] = {
                    "file_name": doc["file_name"],
                    "modified_time": doc.get("modified_time", ""),
                    "chunk_count": 0,
                }
                continue
            new_chunks.extend(doc_chunks)
            self.docs[doc["doc_id"]] = {
                "file_name": doc["file_name"],
                "modified_time": doc.get("modified_time", ""),
                "chunk_count": len(doc_chunks),
            }

        if new_chunks:
            new_vecs = embed_fn([c["chunk_text"] for c in new_chunks])
            self.chunks.extend(new_chunks)
            if self.embeddings.size == 0:
                self.embeddings = new_vecs
            else:
                self.embeddings = np.vstack([self.embeddings, new_vecs]).astype(np.float32)

        self._rebuild_index()
        self._save()

        return {
            "added": added,
            "updated": updated,
            "deleted": len(deleted_ids),
            "unchanged": unchanged,
            "skipped_empty_or_unreadable": skipped,
            "indexed_docs": len(self.docs),
            "total_chunks": len(self.chunks),
        }

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.chunks or self.embeddings.size == 0:
            return []

        k = min(len(self.chunks), top_k * 3 if source_filter else top_k)
        if faiss is not None and self.index is not None:
            scores, indices = self.index.search(query_vec.astype(np.float32), k)
            pairs = list(zip(indices[0].tolist(), scores[0].tolist()))
        else:
            sims = (self.embeddings @ query_vec[0]).astype(float)
            top_idx = np.argsort(sims)[-k:][::-1]
            pairs = [(int(i), float(sims[i])) for i in top_idx]

        results: list[dict[str, Any]] = []
        for idx, score in pairs:
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if source_filter and chunk.get("source") != source_filter:
                continue
            results.append({**chunk, "score": round(float(score), 4)})
            if len(results) >= top_k:
                break
        return results
