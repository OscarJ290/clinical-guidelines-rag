"""Read the PDFs, embed them and store them in ChromaDB. Then build the keyword index.

    uv run python -m scripts.build_index

It can be stopped and run again: PDFs that are already in the index are skipped.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from backend.config import Settings
from scripts import build_keywords

MIN_CHARS = 80  # shorter pieces are page numbers and loose headers
CHUNK_SIZE = 1200
OVERLAP = 200


def read_pages(path: Path) -> list[tuple[int, str]]:
    """Text of each page, by blocks in reading order, which keeps tables readable."""
    import pymupdf

    with pymupdf.open(path) as pdf:
        pages = []
        for number, page in enumerate(pdf, start=1):
            blocks = page.get_text("blocks", sort=True)
            text = "\n".join(b[4].strip() for b in blocks if b[6] == 0 and b[4].strip())
            pages.append((number, clean(text)))
    return pages


def clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"-\n(?=[a-záéíóúüñ])", "", text).strip()  # words cut at the end of a line


def split(text: str) -> list[tuple[int, str]]:
    """Pieces of up to CHUNK_SIZE characters with OVERLAP, cut at a blank line when there is one."""
    pieces, start, position = [], 0, 0
    while start < len(text):
        end = start + CHUNK_SIZE
        if end < len(text):
            cut = text.rfind("\n\n", start, end)
            if cut > start + CHUNK_SIZE // 2:
                end = cut
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHARS:
            pieces.append((position, piece))
        start = end - OVERLAP if end < len(text) else len(text)
        position += 1
    return pieces


def index_pdf(path: Path, collection, embed) -> int:
    ids, texts, metadatas = [], [], []
    for page, text in read_pages(path):
        for position, piece in split(text) if len(text) >= MIN_CHARS else ():
            ids.append(f"{path.stem}__p{page}__c{position}")
            texts.append(piece)
            metadatas.append({"archivo": path.stem, "pagina": page, "chunk": position})
    if ids:
        collection.upsert(ids=ids, documents=texts, embeddings=embed(texts), metadatas=metadatas)
    return len(ids)


def main() -> int:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    from backend.models import Embedder

    settings = Settings.from_env()
    pdfs = sorted(p for p in settings.pdf_dir.rglob("*") if p.suffix.lower() == ".pdf")
    if not pdfs:
        print(f"No PDF files in {settings.pdf_dir}.")
        return 1
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        settings.collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )
    done = {m["archivo"] for batch in build_keywords.batches(collection, ["metadatas"]) for m in batch["metadatas"]}
    pending = [p for p in pdfs if p.stem not in done]
    print(f"{len(pdfs)} PDFs, {len(pending)} to index.")

    embed, failed = Embedder() if pending else None, []
    for number, path in enumerate(pending, start=1):
        try:
            count = index_pdf(path, collection, embed)
        except Exception as exc:  # one damaged PDF must not stop a run of hours
            failed.append(path.name)
            print(f"[{number}/{len(pending)}] {path.name}: FAILED, {type(exc).__name__}: {exc}")
        else:
            print(f"[{number}/{len(pending)}] {path.name}: {count} passages")
    build_keywords.build(collection, settings.keywords_db)
    if failed:
        print(f"{len(failed)} PDFs failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
