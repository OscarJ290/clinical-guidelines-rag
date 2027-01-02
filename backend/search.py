"""Hybrid search: by meaning, by words, and a reranker that reads the finalists.

Search by meaning finds "high blood pressure" when the text says "hypertension", but the
embedding model reads only the first 128 tokens of each passage. Search by words reads all
of it and never misses an exact name, but it knows no synonyms. Reciprocal rank fusion
joins both lists by position, so their scores do not have to be comparable.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from backend.keywords import KeywordIndex, Passage

CANDIDATES = 100  # taken from each search
RERANKED = 20  # read by the reranker
RRF_K = 60  # the usual constant: how fast the weight falls with the position


@dataclass
class SearchResult:
    passages: list[Passage]
    # Best score of the reranker, or None when there is no reranker.
    score: float | None = None
    milliseconds: dict[str, int] = field(default_factory=dict)


class Searcher:
    def __init__(
        self,
        vectors,
        keywords: KeywordIndex,
        embed: Callable[[list[str]], list[list[float]]],
        rerank: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self.vectors = vectors
        self.keywords = keywords
        self.embed = embed
        self.rerank = rerank

    def search(self, question: str, limit: int = 8) -> SearchResult:
        started = time.perf_counter()
        by_meaning = self.vectors.search(self.embed([question])[0], CANDIDATES)
        by_words = self.keywords.search(question, CANDIDATES)
        ids = fuse([by_meaning, by_words])
        found = self.keywords.get(ids[: max(limit, RERANKED if self.rerank else 0)])
        searched = time.perf_counter()
        result = SearchResult(found[:limit], milliseconds={"search": round(1000 * (searched - started))})
        if self.rerank and found:
            scores = self.rerank(question, [f"{p.title}. {p.text}" for p in found])
            by_score = [p.id for _, p in sorted(zip(scores, found), key=lambda pair: -pair[0])]
            best = {i: n for n, i in enumerate(fuse([[p.id for p in found], by_score]))}
            result.passages = sorted(found, key=lambda p: best[p.id])[:limit]
            result.score = max(scores)
            result.milliseconds["rerank"] = round(1000 * (time.perf_counter() - searched))
        result.passages = [self.keywords.complete(p) for p in result.passages]
        return result


def fuse(rankings: list[list[str]]) -> list[str]:
    """Reciprocal rank fusion: a passage near the top of both lists beats one on top of a single list."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + position)
    return sorted(scores, key=lambda item: -scores[item])
