"""The scripts, with a real ChromaDB index of a few invented pages."""

import chromadb
import pymupdf
import pytest
from chromadb.config import Settings as ChromaSettings

from backend.vectors import VectorIndex
from scripts import build_index, build_keywords
from scripts.build_index import CHUNK_SIZE, OVERLAP, clean, split


def fake_embed(texts):
    return [[float(len(t)), float(t.count("a")), 1.0] for t in texts]


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "DEMO-001-26-ER.pdf"
    document = pymupdf.open()
    for text in ("Guía de Práctica Clínica\nHidratación en caminatas largas de verano\nEvidencias y Recomendaciones", "7"):
        page = document.new_page()
        page.insert_textbox((50, 50, 500, 700), text * (1 if text == "7" else 1))
    page = document.new_page()
    page.insert_textbox((50, 50, 500, 700), "Se recomienda beber agua cada dos horas. " * 40, fontsize=9)
    document.save(path)
    return path


@pytest.fixture
def collection(tmp_path):
    path = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
    return path, client.create_collection("guias_medicas", embedding_function=None)


def test_split_overlaps_and_prefers_blank_lines():
    text = "a" * 700 + "\n\n" + "b" * 900
    pieces = [piece for _, piece in split(text)]
    assert pieces[0] == "a" * 700
    assert pieces[1].endswith("b") and pieces[1].startswith("a" * (OVERLAP - 2))
    long = "x" * 3000
    assert max(len(piece) for _, piece in split(long)) == CHUNK_SIZE
    assert split("too short") == []


def test_clean_joins_words_cut_at_the_end_of_a_line():
    assert clean("hiper-\ntensión\n\n\n\nfin") == "hipertensión\n\nfin"


def test_from_pdf_to_both_indexes(pdf, collection, tmp_path):
    path, chroma = collection
    count = build_index.index_pdf(pdf, chroma, fake_embed)
    assert count == chroma.count() == 3  # the cover and two pieces of page 3; page 2 has one character

    index = build_keywords.build(chroma, tmp_path / "keywords.db")
    found = index.get(index.search("beber agua", 5))
    assert {p.page for p in found} == {3}
    assert found[0].title == "Hidratación en caminatas largas de verano"

    vectors = VectorIndex(path, "guias_medicas")
    assert set(vectors.search([1.0, 1.0, 1.0], 3)) == {f"DEMO-001-26-ER__p{p}__c{c}" for p, c in ((1, 0), (3, 0), (3, 1))}


def test_opening_a_damaged_index_never_deletes_it(tmp_path):
    """Version 1 deleted chroma.sqlite3 when it could not read it, for example while it was locked."""
    path = tmp_path / "chroma"
    path.mkdir()
    (path / "chroma.sqlite3").write_bytes(b"not a database, but hours of work")
    with pytest.raises(Exception):
        VectorIndex(path, "guias_medicas")
    assert (path / "chroma.sqlite3").read_bytes() == b"not a database, but hours of work"


def test_a_missing_index_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts.build_index"):
        VectorIndex(tmp_path, "guias_medicas")
