"""Build the keyword index from the ChromaDB index. Nothing is embedded again.

    uv run python -m scripts.build_keywords
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path

from backend.config import Settings
from backend.keywords import KeywordIndex, Passage
from backend.text import guide_code
from backend.titles import read_titles

BATCH = 5000


def batches(collection, include: list[str]) -> Iterator[dict]:
    offset = 0
    while True:
        batch = collection.get(limit=BATCH, offset=offset, include=include)
        if not batch["ids"]:
            return
        yield batch
        offset += len(batch["ids"])


def build(collection, path: Path) -> KeywordIndex:
    started = time.perf_counter()
    rows = [
        (chunk_id, meta["archivo"], meta["pagina"], meta.get("chunk", 0), text)
        for batch in batches(collection, ["documents", "metadatas"])
        for chunk_id, meta, text in zip(batch["ids"], batch["metadatas"], batch["documents"])
    ]
    index = KeywordIndex.build(path, with_titles(rows))
    count = index.count()
    print(
        f"Keyword index: {count['passages']} passages from {count['documents']} documents "
        f"in {time.perf_counter() - started:.0f} s."
    )
    return index


def with_titles(rows: list[tuple[str, str, int, int, str]]) -> Iterator[Passage]:
    """Add to each passage the title of its guideline, taken from the pages of its documents."""
    pages: dict[str, list[str]] = {}
    for _, file, page, position, text in sorted(rows, key=lambda r: (r[1], r[2], r[3])):
        if position == 0:
            pages.setdefault(file, []).append(text)
    titles = read_titles(pages)
    for chunk_id, file, page, position, text in rows:
        yield Passage(chunk_id, file, page, position, titles.get(guide_code(file), guide_code(file)), text)


def main() -> int:
    from backend.vectors import VectorIndex

    settings = Settings.from_env()
    try:
        vectors = VectorIndex(settings.chroma_dir, settings.collection)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    build(vectors.collection, settings.keywords_db)
    return 0


if __name__ == "__main__":
    sys.exit(main())
