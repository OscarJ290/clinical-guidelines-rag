"""The covers below copy the defects found in the real PDFs."""

import pytest

from backend.titles import best_title, clean_title, read_titles, running_title


@pytest.mark.parametrize(
    "cover, title",
    [
        (
            "Guía de Práctica Clínica \n \n \nDiagnóstico y Tratamiento \npara la Fiebre Tifoidea \n \n"
            "Evidencias y Recomendaciones \nNúmero  de  Registro: IMSS-259-10",
            "Diagnóstico y Tratamiento para la Fiebre Tifoidea",
        ),
        (
            "GUÍA DE PRÁCTICA CLÍNICAgpc  Diagnóstico y tratamiento de    CETOACIDOSIS DIABÉTICA   en niños y adultos"
            "Evidencias y recomendacionesCatálogo maestro de guías de práctica clínica:SSA-227-09",
            "Diagnóstico y tratamiento de CETOACIDOSIS DIABÉTICA en niños y adultos",
        ),
        (
            "2 \n \nDiagnóstico y tratamiento de la fibrilación auricular \n \n \nAve. Reforma No. 450, piso 13.",
            "Diagnóstico y tratamiento de la fibrilación auricular",
        ),
        (  # each piece of text four times, as shadowed letters are stored
            "Prevención y Tratamiento de la Prevención y Tratamiento de la Prevención y Tratamiento de la "
            "Prevención y Tratamiento de la OSTEOPOROSIS",
            "Prevención y Tratamiento de la OSTEOPOROSIS",
        ),
        (
            "gpcDiagnóstico yTratamiento de laURTICARIA CRÓNICAen adultosEn los tres niveles",
            "Diagnóstico y Tratamiento de la URTICARIA CRÓNICA en adultos En los tres niveles",
        ),
        ("tratamiento de la infección nfección nfección nfección de vías", "tratamiento de la infección de vías"),
    ],
)
def test_covers(cover, title):
    assert clean_title(cover) == title


def test_the_header_of_the_pages_is_a_better_source():
    pages = [f"{n} \nManejo del esguince de tobillo \n4.{n} Evidencia / Recomendación texto {n}" for n in range(9)]
    assert running_title(pages) == "Manejo del esguince de tobillo"
    assert running_title(pages[:3]) == ""  # too few pages to know


def test_the_cleanest_candidate_wins():
    broken = "Diagnóst Diagnóstico de ico de HIPERPROLACTINEMIA 644----13"
    clean = "Diagnóstico de hiperprolactinemia"
    assert best_title([broken, "", clean]) == clean
    assert best_title(["", "corto"]) == ""


def test_a_guideline_without_a_title_keeps_its_code():
    assert read_titles({"DEMO-009-26-ER": ["Esta Guía puede ser descargada de Internet"]}) == {
        "DEMO-009-26": "DEMO-009-26"
    }


def test_both_documents_of_a_guideline_help_each_other():
    documents = {
        "DEMO-001-26-ER": ["Coordinador de laboratorio, Hospital de la Raza, 4.24 Pediatras"],
        "DEMO-001-26-RR": ["Guía de Referencia Rápida Hidratación en caminatas GPC"],
    }
    assert read_titles(documents) == {"DEMO-001-26": "Hidratación en caminatas"}
