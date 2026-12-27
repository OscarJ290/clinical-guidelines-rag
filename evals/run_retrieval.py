"""Does the search find the right guideline? It needs the local index, and no API key.

    uv run python -m evals.run_retrieval
    uv run python -m evals.run_retrieval --save

Each question was written from one guideline of a random sample. A search is right when a
passage of that guideline is in the results. Other guidelines can also answer some of the
questions and are counted as misses, so the real numbers are a little higher.

The 60 development questions were used to choose the method. The 40 held out questions
come from other guidelines, and were written and measured after the method was chosen.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import date
from pathlib import Path

from backend.config import Settings
from backend.search import Searcher

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "retrieval.json"
TOP = 8  # passages given to the model
SPLITS = {"dev": "development", "held_out": "held out"}

# The synonyms of version 1, to measure what it did.
V1_SYNONYMS = {
    "tratamiento": ["manejo", "terapéutica", "esquema farmacológico"],
    "diagnóstico": ["criterios diagnósticos", "identificación", "detección"],
    "síntomas": ["manifestaciones clínicas", "signos", "cuadro clínico"],
    "dosis": ["dosificación", "posología", "cantidad"],
    "prevención": ["profilaxis", "medidas preventivas"],
    "complicaciones": ["efectos adversos", "riesgos", "pronóstico"],
    "seguimiento": ["monitoreo", "control", "vigilancia"],
}


def load_questions() -> dict:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def v1_search(searcher: Searcher, question: str) -> list[str]:
    """What version 1 did: up to four variants of the question, joined by distance."""
    variants = [question]
    for word, synonyms in V1_SYNONYMS.items():
        if word in question.lower():
            variants += [question.lower().replace(word, s) for s in synonyms]
            break
    best: dict[str, float] = {}
    for vector in searcher.embed(variants):
        for passage_id, distance in searcher.vectors.nearest(vector, 10):
            best[passage_id] = min(distance, best.get(passage_id, distance))
    return sorted(best, key=best.get)[:TOP]


def methods(searcher: Searcher) -> dict:
    no_rerank = Searcher(searcher.vectors, searcher.keywords, searcher.embed)
    found = {
        "Version 1: vectors and synonyms": lambda q: v1_search(searcher, q),
        "Keywords only": lambda q: searcher.keywords.search(q, TOP),
        "Hybrid": lambda q: [p.id for p in no_rerank.search(q, TOP).passages],
    }
    if searcher.rerank:
        found["Hybrid and reranker"] = lambda q: [p.id for p in searcher.search(q, TOP).passages]
    return found


def guide_number(passage_id: str) -> str:
    match = re.search(r"-(\d+-\d+)", passage_id)
    return match.group(1) if match else ""


def measure(search, questions: list[dict]) -> dict:
    positions, seconds = [], []
    for item in questions:
        started = time.perf_counter()
        found = [guide_number(i) for i in search(item["question"])]
        seconds.append(time.perf_counter() - started)
        positions.append(found.index(item["guide"]) + 1 if item["guide"] in found else 0)
    return {
        "questions": len(questions),
        "first": sum(p == 1 for p in positions),
        "top_3": sum(1 <= p <= 3 for p in positions),
        "top_8": sum(p > 0 for p in positions),
        "mrr": round(sum(1 / p for p in positions if p) / len(positions), 3),
        "median_ms": round(1000 * statistics.median(seconds)),
        "missed": [q["guide"] for q, p in zip(questions, positions) if not p],
    }


def measure_threshold(searcher: Searcher, data: dict, minimum: float) -> dict:
    def passing(questions: list[str]) -> int:
        return sum(searcher.search(q).score >= minimum for q in questions)

    medical = [q["question"] for q in data["questions"]]
    return {
        "min_score": minimum,
        "medical": len(medical),
        "medical_accepted": passing(medical),
        "off_topic": len(data["off_topic"]),
        "off_topic_stopped": len(data["off_topic"]) - passing(data["off_topic"]),
    }


def run(searcher: Searcher, minimum: float) -> dict:
    data = load_questions()
    results = {
        split: {
            name: measure(search, [q for q in data["questions"] if q["split"] == split])
            for name, search in methods(searcher).items()
        }
        for split in SPLITS
    }
    report = {"date": date.today().isoformat(), "index": searcher.keywords.count(), "results": results}
    if searcher.rerank:
        report["threshold"] = measure_threshold(searcher, data, minimum)
    return report


def as_table(report: dict) -> str:
    lines = []
    for split, name in SPLITS.items():
        results = report["results"][split]
        total = next(iter(results.values()))["questions"]
        lines += [
            f"| {total} {name} questions | First result | In the first 3 | In the first 8 | MRR |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for method, r in results.items():
            cells = (f"{r[key]} ({100 * r[key] / total:.0f}%)" for key in ("first", "top_3", "top_8"))
            lines.append(f"| {method} | {' | '.join(cells)} | {r['mrr']:.2f} |")
        lines.append("")
    return "\n".join(lines).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help=f"write {RESULTS.name}")
    args = parser.parse_args()
    from backend.main import load_searcher

    settings = Settings.from_env()
    report = run(load_searcher(settings), settings.min_score)
    print(as_table(report))
    print("\nMedian time in ms:", {k: v["median_ms"] for k, v in report["results"]["held_out"].items()})
    if "threshold" in report:
        t = report["threshold"]
        print(
            f"Minimum score {t['min_score']}: {t['medical_accepted']} of {t['medical']} medical questions pass, "
            f"{t['off_topic_stopped']} of {t['off_topic']} other questions are stopped."
        )
    if args.save:
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
