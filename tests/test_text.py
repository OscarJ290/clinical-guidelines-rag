import pytest

from backend.text import guide_code, letters, plain, search_terms


def test_search_terms_drop_accents_and_common_words():
    question = "¿Cuál es el tratamiento de la hipertensión arterial en un niño de 5 años?"
    assert search_terms(question) == ["tratamiento", "hipertension", "arterial", "nino", "5", "anos"]


def test_a_question_of_common_words_has_no_terms():
    assert search_terms("¿Qué es esto?") == []


def test_plain_and_letters():
    assert plain("Diagnóstico Oportuno") == "diagnostico oportuno"
    assert letters("en  los\ncasos, (5 mg)") == letters("enlos casos 5mg")


@pytest.mark.parametrize(
    "file, code",
    [("IMSS-076-08-ER", "IMSS-076-08"), ("SSA-489-11-RR", "SSA-489-11"), ("notes", "notes")],
)
def test_both_versions_share_a_code(file, code):
    assert guide_code(file) == code
