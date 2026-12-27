"""Semantic search in the local ChromaDB index. This module only reads it."""

from __future__ import annotations

from pathlib import Path


class VectorIndex:
    def __init__(self, path: Path, collection: str) -> None:
        if not (path / "chroma.sqlite3").is_file():
            raise FileNotFoundError(f"there is no ChromaDB index in {path}: run python -m scripts.build_index")
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_collection(collection, embedding_function=None)

    def nearest(self, embedding: list[float], limit: int) -> list[tuple[str, float]]:
        """Ids and distances of the nearest passages, nearest first."""
        found = self.collection.query(query_embeddings=[embedding], n_results=limit, include=["distances"])
        return list(zip(found["ids"][0], found["distances"][0]))

    def search(self, embedding: list[float], limit: int) -> list[str]:
        return [passage_id for passage_id, _ in self.nearest(embedding, limit)]

    def count(self) -> int:
        return self.collection.count()
