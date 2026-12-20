"""Local vector index (ChromaDB, persisted on disk, cosine similarity)."""
from __future__ import annotations

import logging
import hashlib
import re
from collections import Counter
from pathlib import Path

import chromadb

from .chunking import SUPPORTED_EXTENSIONS, load_chunks
from .config import settings

log = logging.getLogger("ps7.store")

_embedder = None
_client = None
_collection = None


def get_embedder():
    """ChromaDB built-in ONNX embedding function; no separate PyTorch stack required."""
    global _embedder
    if _embedder is None:
        from chromadb.utils import embedding_functions

        _embedder = embedding_functions.DefaultEmbeddingFunction()
    return _embedder


def set_embedder(fn) -> None:
    """Swap the embedding function (used by the unit tests)."""
    global _embedder
    _embedder = fn


def reset() -> None:
    """Forget cached handles so settings/paths are re-read (used by the unit tests)."""
    global _client, _collection
    _client = None
    _collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        settings.db_dir.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(settings.db_dir),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=settings.collection,
            embedding_function=get_embedder(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def count() -> int:
    return get_collection().count()


def ingest_file(path: Path) -> int:
    """Index a new version before removing the previous version."""
    chunks = load_chunks(path, max_words=settings.chunk_words)
    collection = get_collection()
    old = collection.get(where={"source": path.name}, include=["metadatas"])
    old_ids = old.get("ids", []) or []
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    new_ids = []
    for start in range(0, len(chunks), 128):
        batch = chunks[start:start + 128]
        ids = [f"{c.record_id}@{digest}" for c in batch]
        new_ids.extend(ids)
        collection.upsert(ids=ids, documents=[c.text for c in batch],
            metadatas=[{"source": c.source, "record_id": c.record_id, "content_hash": digest} for c in batch])
    stale = [item for item in old_ids if item not in set(new_ids)]
    if stale:
        collection.delete(ids=stale)
    return len(chunks)

def ingest_directory() -> dict[str, int]:
    results: dict[str, int] = {}
    if not settings.data_dir.exists():
        return results
    for path in sorted(settings.data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                results[path.name] = ingest_file(path)
            except Exception:
                log.exception("Could not index %s", path.name)
    return results


def ensure_indexed() -> int:
    """Index ./data on first start; afterwards reuse the persisted index."""
    # Reconcile new and changed bundled files whenever the app starts.
    if settings.data_dir.exists():
        for path in sorted(settings.data_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    existing = get_collection().get(where={"source": path.name}, include=["metadatas"])
                    metas = existing.get("metadatas", []) or []
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
                    if not metas or any(m.get("content_hash") != digest for m in metas):
                        ingest_file(path)
                except Exception:
                    log.exception("Could not reconcile %s", path.name)
    return count()


def list_documents() -> list[dict]:
    metas = get_collection().get(include=["metadatas"])["metadatas"] or []
    counts = Counter(m["source"] for m in metas)
    return [{"source": name, "chunks": n} for name, n in sorted(counts.items())]


def delete_document(name: str) -> int:
    collection = get_collection()
    before = collection.count()
    collection.delete(where={"source": name})
    return before - collection.count()


def search(question: str, top_k: int) -> list[dict]:
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    res = collection.query(
        query_texts=[question],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(
            {
                "record_id": meta["record_id"],
                "source": meta["source"],
                "text": text,
                "similarity": round(1.0 - float(dist), 4),  # cosine distance -> similarity
            }
        )
    q_terms = set(re.findall(r"[a-z0-9%]+", question.lower()))
    for hit in hits:
        terms = set(re.findall(r"[a-z0-9%]+", hit["text"].lower()))
        overlap = len(q_terms & terms) / max(1, len(q_terms))
        hit["similarity"] = round(min(1.0, hit["similarity"] + settings.lexical_weight * overlap), 4)
    return sorted(hits, key=lambda item: item["similarity"], reverse=True)
