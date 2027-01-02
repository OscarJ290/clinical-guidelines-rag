"""Keyword search with SQLite FTS5 and BM25.

This index also keeps the text of every passage, so a search needs only ids from the
vector store. Building it from an existing ChromaDB index takes seconds, because no
passage is embedded again.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

from backend.text import guide_code, search_terms

SCHEMA = """
CREATE TABLE passages (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    file TEXT NOT NULL,
    page INTEGER NOT NULL,
    position INTEGER NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE passages_fts USING fts5(
    title, text, content='passages', content_rowid='rowid', tokenize="unicode61 remove_diacritics 2"
);
"""


REACH = 300  # characters taken at most from each neighbour to finish a sentence
SENTENCE_START = re.compile(r"[.;:?!]\s+|\n\s*\n|\n(?=\s*[•*A-ZÁÉÍÓÚÑ\d])")
SENTENCE_END = re.compile(r"[.?!](?=\s|$)|\n\s*\n")


@dataclass(frozen=True)
class Passage:
    id: str
    file: str
    page: int
    position: int
    title: str
    text: str

    @property
    def guide(self) -> str:
        return guide_code(self.file)


class KeywordIndex:
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist: run python -m scripts.build_keywords")
        self.path = path

    @classmethod
    def build(cls, path: Path, passages: Iterable[Passage]) -> KeywordIndex:
        """Write a new index. The old one is replaced only when the new one is complete."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".building")
        temporary.unlink(missing_ok=True)
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript(SCHEMA)
            db.executemany(
                "INSERT INTO passages (id, file, page, position, title, text) VALUES (?, ?, ?, ?, ?, ?)",
                ((p.id, p.file, p.page, p.position, p.title, p.text) for p in passages),
            )
            db.execute("INSERT INTO passages_fts (passages_fts) VALUES ('rebuild')")
            db.execute("INSERT INTO passages_fts (passages_fts) VALUES ('optimize')")
            db.commit()
        temporary.replace(path)
        return cls(path)

    def search(self, question: str, limit: int) -> list[str]:
        """Ids of the passages with the words of the question, best first."""
        terms = search_terms(question)
        if not terms:
            return []
        # Terms are quoted, so nothing the user writes is read as FTS5 syntax.
        query = " OR ".join(f'"{term}"' for term in terms)
        sql = (
            "SELECT p.id FROM passages_fts JOIN passages p ON p.rowid = passages_fts.rowid "
            "WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts) LIMIT ?"
        )
        with closing(self._connect()) as db:
            return [row[0] for row in db.execute(sql, (query, limit))]

    def get(self, ids: list[str]) -> list[Passage]:
        """Passages in the order of the ids. Unknown ids are left out."""
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        sql = f"SELECT id, file, page, position, title, text FROM passages WHERE id IN ({marks})"
        with closing(self._connect()) as db:
            found = {row[0]: Passage(*row) for row in db.execute(sql, ids)}
        return [found[i] for i in ids if i in found]

    def complete(self, passage: Passage) -> Passage:
        """The passage with its first and last sentences whole.

        Passages are cut by size. One real cut fell inside "No se recomienda el uso d|e leche
        de cabra": without its first words, the passage says the opposite of the guideline.
        """
        sql = "SELECT text FROM passages WHERE file = ? AND page = ? AND position = ?"
        with closing(self._connect()) as db:
            before, after = (
                db.execute(sql, (passage.file, passage.page, passage.position + step)).fetchone() for step in (-1, 1)
            )
        text = passage.text
        if before:
            text = _missing_start(before[0], passage.text) + text
        if after:
            text += _missing_end(passage.text, after[0])
        return replace(passage, text=text)

    def count(self) -> dict[str, int]:
        with closing(self._connect()) as db:
            passages, files = db.execute("SELECT count(*), count(DISTINCT file) FROM passages").fetchone()
        return {"passages": passages, "documents": files}

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)


def _overlap(first: str, second: str) -> int:
    """How many characters end the first text and also start the second."""
    longest = min(len(first), len(second), REACH)
    return next((size for size in range(longest, 9, -1) if first.endswith(second[:size])), 0)


def _missing_start(before: str, text: str) -> str:
    shared = _overlap(before, text)
    if not shared:
        return ""
    head = before[:-shared][-REACH:]
    starts = [match.end() for match in SENTENCE_START.finditer(head)]
    return head[starts[-1] :] if starts else head[head.find(" ") + 1 :]


def _missing_end(text: str, after: str) -> str:
    shared = _overlap(text, after)
    if not shared or SENTENCE_END.search(text[-1:]):
        return ""
    tail = after[shared:][:REACH]
    end = SENTENCE_END.search(tail)
    return tail[: end.end()] if end else tail[: tail.rfind(" ") + 1]
