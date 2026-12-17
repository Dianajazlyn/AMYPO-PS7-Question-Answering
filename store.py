"""Local vector index (ChromaDB, persisted on disk, cosine similarity)."""
from __future__ import annotations

import logging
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
    """(Re)index one file. Chunks of an earlier version of the same file are replaced."""
    chunks = load_chunks(path, max_words=settings.chunk_words)
    collection = get_collection()
    collection.delete(where={"source": path.name})
    for start in range(0, len(chunks), 128):
        batch = chunks[start:start + 128]
        collection.upsert(
            ids=[c.record_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[{"source": c.source, "record_id": c.record_id} for c in batch],
        )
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
    if count() == 0:
        log.info("Index is empty - indexing %s", settings.data_dir)
        ingest_directory()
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
    return hits
