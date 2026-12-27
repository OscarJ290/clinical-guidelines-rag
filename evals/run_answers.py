"""Ask the 100 questions to the whole system and measure the answers. It calls the API.

    uv run python -m evals.run_answers --max-questions 10
    uv run python -m evals.run_answers --save

It counts what code can prove: how many questions get an answer, how many statements
carry a quote that is really in the guideline, and whether the right guideline is cited.
It does not say whether an answer is good medicine. That takes a clinician.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from datetime import date
from pathlib import Path

from backend.answer import ModelError, write_answer
from backend.config import Settings
from backend.main import load_client, load_searcher
from evals.run_retrieval import guide_number, load_questions

RESULTS = Path(__file__).parent / "results"


def ask(searcher, client, settings: Settings, question: str) -> dict:
    started = time.perf_counter()
    found = searcher.search(question)
    if found.score is not None and found.score < settings.min_score:
        return {"outcome": "off_topic", "cost_usd": 0.0, "seconds": round(time.perf_counter() - started, 2)}
    answer = write_answer(client, settings.model, question, found.passages)
    return {
        "outcome": "answered" if answer.answered else "not_found",
        "answer": answer.text,
        "cited": sorted({guide_number(found.passages[s.passage - 1].id) for s in answer.statements}),
        "statements": len(answer.statements),
        "removed": answer.unsupported,
        "cost_usd": answer.cost_usd or 0.0,
        "seconds": round(time.perf_counter() - started, 2),
    }


def summarize(rows: list[dict]) -> dict:
    medical = [r for r in rows if r["guide"]]
    other = [r for r in rows if not r["guide"]]
    answered = [r for r in medical if r["outcome"] == "answered"]
    proven = sum(r.get("statements", 0) for r in rows)
    removed = sum(len(r.get("removed", ())) for r in rows)
    return {
        "medical_questions": len(medical),
        "answered": len(answered),
        "right_guideline_cited": sum(r["guide"] in r["cited"] for r in answered),
        "off_topic_questions": len(other),
        "off_topic_answered": sum(r["outcome"] == "answered" for r in other),
        "statements_with_proof": proven,
        "statements_removed": removed,
        "errors": sum(r["outcome"] == "error" for r in rows),
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-questions", type=int, default=120)
    parser.add_argument("--max-cost", type=float, default=0.50, help="stop after this many USD")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    settings, data = Settings.from_env(), load_questions()
    questions = [(q["guide"], q["question"]) for q in data["questions"]] + [("", q) for q in data["off_topic"]]
    random.Random(1).shuffle(questions)
    questions = questions[: args.max_questions]
    searcher, client = load_searcher(settings), load_client()

    rows: list[dict] = []
    for guide, question in questions:
        if sum(r["cost_usd"] for r in rows) >= args.max_cost:
            print(f"Stopped at {args.max_cost} USD.")
            break
        try:
            row = ask(searcher, client, settings, question)
        except ModelError as exc:
            row = {"outcome": "error", "error": str(exc), "cost_usd": 0.0, "seconds": 0.0}
        rows.append({"guide": guide, "question": question} | row)
        print(f"[{len(rows)}/{len(questions)}] {row['outcome']}", flush=True)

    summary = {"date": date.today().isoformat(), "model": settings.model} | summarize(rows)
    print(json.dumps(summary, indent=1))
    if args.save:
        path = RESULTS / f"answers_{settings.model}_{summary['date']}.json"
        path.write_text(json.dumps(summary | {"rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved: {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
