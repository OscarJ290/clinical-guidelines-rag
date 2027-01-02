import json

from backend.search import Searcher
from evals import run_answers, run_retrieval
from evals.run_retrieval import guide_number


def test_the_question_set_is_complete():
    data = run_retrieval.load_questions()
    splits = [q["split"] for q in data["questions"]]
    assert (splits.count("dev"), splits.count("held_out"), len(data["off_topic"])) == (60, 40, 20)
    # No guideline is in both splits: the held out questions are really new.
    assert len({q["guide"] for q in data["questions"]}) == 100


def test_guide_number():
    assert guide_number("IMSS-076-08-ER__p12__c0") == "076-08"
    assert guide_number("other") == ""


def test_measure_counts_positions():
    answers = {"a": ["X-001-01-ER__p1__c0"], "b": ["X-009-09-ER__p1__c0", "X-002-02-RR__p1__c0"], "c": []}
    questions = [{"question": q, "guide": g} for q, g in (("a", "001-01"), ("b", "002-02"), ("c", "003-03"))]
    result = run_retrieval.measure(answers.get, questions)
    assert (result["first"], result["top_3"], result["top_8"]) == (1, 2, 2)
    assert result["mrr"] == 0.5
    assert result["missed"] == ["003-03"]


def test_the_report_runs_end_to_end(searcher):
    searcher.vectors.nearest = lambda vector, limit: [(i, 1.0) for i in searcher.vectors.search(vector, limit)]
    report = run_retrieval.run(searcher, minimum=-5.0)
    assert set(report["results"]["held_out"]) == {
        "Version 1: vectors and synonyms", "Keywords only", "Hybrid", "Hybrid and reranker",
    }  # fmt: skip
    assert report["threshold"]["off_topic"] == 20
    assert run_retrieval.as_table(report).count("| Hybrid |") == 2
    without = run_retrieval.run(Searcher(searcher.vectors, searcher.keywords, searcher.embed), minimum=-5.0)
    assert "threshold" not in without


def test_the_readme_shows_the_saved_results():
    readme = (run_retrieval.HERE.parent / "README.md").read_text(encoding="utf-8")
    saved = json.loads(run_retrieval.RESULTS.read_text(encoding="utf-8"))
    for table in run_retrieval.as_table(saved).split("\n\n"):
        assert table in readme


def test_answers_are_summarized():
    rows = [
        {"guide": "001-01", "outcome": "answered", "cited": ["001-01"], "statements": 3, "removed": ["x"], "cost_usd": 0.001, "seconds": 2},
        {"guide": "002-02", "outcome": "answered", "cited": ["009-09"], "statements": 2, "removed": [], "cost_usd": 0.001, "seconds": 4},
        {"guide": "003-03", "outcome": "not_found", "cited": [], "statements": 0, "removed": [], "cost_usd": 0.001, "seconds": 3},
        {"guide": "", "outcome": "off_topic", "cost_usd": 0.0, "seconds": 1},
    ]  # fmt: skip
    summary = run_answers.summarize(rows)
    assert (summary["medical_questions"], summary["answered"], summary["right_guideline_cited"]) == (3, 2, 1)
    assert (summary["statements_with_proof"], summary["statements_removed"]) == (5, 1)
    assert (summary["off_topic_questions"], summary["off_topic_answered"]) == (1, 0)
