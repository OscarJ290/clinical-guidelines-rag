import pytest

from backend.keywords import KeywordIndex, Passage
from backend.search import Searcher, fuse


def test_words_are_found_without_accents_and_best_first(keywords):
    found = keywords.get(keywords.search("¿Cuántos kg puede llevar una MOCHILA?", 5))
    assert [p.file for p in found] == ["DEMO-002-26-RR", "DEMO-002-26-ER"]


def test_the_title_counts_as_part_of_the_passage(keywords):
    found = keywords.get(keywords.search("pantalla", 5))  # the word is only in the title
    assert [p.file for p in found] == ["DEMO-003-26-ER"]


@pytest.mark.parametrize("question", ['" OR 1=1 --', "NEAR(agua sol)", "agua*", "(", "¿?"])
def test_a_question_is_never_read_as_query_syntax(keywords, question):
    keywords.search(question, 5)  # must not raise


def test_get_keeps_the_order_and_ignores_unknown_ids(keywords, passages):
    ids = [passages[2].id, "missing", passages[0].id]
    assert keywords.get(ids) == [passages[2], passages[0]]


def test_a_failed_build_keeps_the_index_that_worked(keywords, passages):
    def broken():
        yield passages[0]
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        KeywordIndex.build(keywords.path, broken())
    assert KeywordIndex(keywords.path).count() == {"passages": 5, "documents": 4}


def index_of(tmp_path, *texts):
    passages = [Passage(f"A-001-01-ER__p1__c{n}", "A-001-01-ER", 1, n, "Leche", t) for n, t in enumerate(texts)]
    return KeywordIndex.build(tmp_path / "cut.db", passages), passages


def test_a_passage_cut_inside_a_sentence_gets_it_back(tmp_path):
    """Copied from a real cut. The second passage alone says the opposite of the guideline."""
    page = (
        "La alergia se confirma con el retiro de la leche. No se recomienda el uso de leche de otros mamíferos "
        "como cabra u oveja para el tratamiento. Se vigila el peso cada mes. Fin de la sección."
    )
    index, passages = index_of(tmp_path, page[:95], page[75:150], page[130:])
    assert passages[1].text.startswith("e leche de otros mam")
    assert index.complete(passages[1]).text == (
        "No se recomienda el uso de leche de otros mamíferos como cabra u oveja para el tratamiento. "
        "Se vigila el peso cada mes."
    )
    assert index.complete(passages[0]).text == page[: page.index(" Se vigila")]
    assert index.complete(passages[2]).text.endswith("Fin de la sección.")


def test_whole_sentences_and_unrelated_neighbours_are_left_alone(tmp_path):
    index, passages = index_of(tmp_path, "Primera idea completa.", "Segunda idea completa.")
    assert index.complete(passages[1]) == passages[1]


def test_a_missing_index_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts.build_keywords"):
        KeywordIndex(tmp_path / "nothing.db")


def test_fusion_prefers_what_both_lists_have():
    assert fuse([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"
    assert fuse([["a"], []]) == ["a"]


def test_meaning_finds_what_words_cannot(searcher):
    """No passage has the word "sed" (thirst): only the vector search knows it is about water."""
    result = searcher.search("sed")
    assert result.passages[0].page == 5
    assert set(result.milliseconds) == {"search", "rerank"}


def test_the_reranker_decides_among_the_finalists(searcher):
    result = searcher.search("descanso visual de 20 segundos", limit=2)
    assert result.passages[0].file == "DEMO-003-26-ER"
    assert len(result.passages) == 2
    assert result.score == 3.0  # three words in common


def test_without_reranker_there_is_no_score(searcher):
    plain_searcher = Searcher(searcher.vectors, searcher.keywords, searcher.embed)
    result = plain_searcher.search("mochila")
    assert result.passages[0].guide == "DEMO-002-26"
    assert result.score is None
