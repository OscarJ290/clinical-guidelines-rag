import os
import socket
from types import SimpleNamespace

import pytest

from backend.keywords import KeywordIndex, Passage
from backend.search import Searcher
from backend.text import plain


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test can reach the API, download a model or cost money."""

    real_connect = socket.socket.connect

    def guarded(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
            raise AssertionError(f"a test tried to connect to {address[0]}")
        return real_connect(sock, address)

    def blocked(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr("backend.config.load_dotenv", lambda *args, **kwargs: False)


# Invented texts: the tests need no real guideline.
TEXTS = {
    ("DEMO-001-26-ER", 5): "Se recomienda beber agua cada dos horas durante una caminata larga en clima cálido.",
    ("DEMO-001-26-ER", 9): "El sombrero de ala ancha protege del sol. Evidencia de nivel III en caminatas de verano.",
    ("DEMO-002-26-ER", 4): "Para el dolor de espalda por mochila, ajustar las correas y no cargar más de 5 kg.",
    ("DEMO-002-26-RR", 2): "Mochila: máximo 5 kg. Revisar las correas cada semana.",
    ("DEMO-003-26-ER", 7): "El descanso visual consiste en mirar a 6 metros de distancia durante 20 segundos.",
}
TITLES = {
    "DEMO-001-26": "Hidratación en caminatas",
    "DEMO-002-26": "Uso correcto de la mochila escolar",
    "DEMO-003-26": "Descanso visual frente a la pantalla",
}


@pytest.fixture
def passages():
    return [
        Passage(f"{file}__p{page}__c0", file, page, 0, TITLES[file.rsplit("-", 1)[0]], text)
        for (file, page), text in TEXTS.items()
    ]


@pytest.fixture
def keywords(tmp_path, passages):
    return KeywordIndex.build(tmp_path / "keywords.db", passages)


class FakeVectors:
    """Meaning, reduced to a table: which passages are close to a question with a given word."""

    def __init__(self, passages, near):
        self.passages, self.near = passages, near

    def search(self, embedding, limit):
        first = [p.id for word in embedding for p in self.passages if self.near.get(word) == p.id]
        return (first + [p.id for p in self.passages if p.id not in first])[:limit]


def fake_embed(texts):
    return [plain(text).split() for text in texts]


def overlap(question, texts):
    """A reranker that counts shared words. Zero shared words is a low score."""
    words = {w for w in plain(question).replace("?", "").split() if len(w) > 3}
    return [len(words & set(plain(t).replace(".", "").replace(",", "").split())) * 3.0 - 6 for t in texts]


@pytest.fixture
def searcher(passages, keywords):
    near = {"sed": "DEMO-001-26-ER__p5__c0"}
    return Searcher(FakeVectors(passages, near), keywords, fake_embed, overlap)


@pytest.fixture
def fake_client():
    """Stands in for the Anthropic client: returns each reply in order, or raises it."""

    class Client:
        def __init__(self, *replies):
            self.replies, self.requests, self.messages = list(replies), [], self

        def create(self, **request):
            self.requests.append(request)
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if isinstance(reply, Exception):
                raise reply
            return reply

    return Client


@pytest.fixture
def model_reply():
    def make(text, stop_reason="end_turn", tokens=(2000, 300)):
        thinking = SimpleNamespace(type="thinking", thinking="")
        usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1])
        content = [thinking, SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)

    return make
