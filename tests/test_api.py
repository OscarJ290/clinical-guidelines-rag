import json
import logging

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app

ANSWER = json.dumps(
    {
        "answered": True,
        "statements": [
            {"text": "Máximo 5 kg.", "passage": 1, "quote": "Mochila: máximo 5 kg. Revisar las correas"},
            {"text": "Usa ruedas.", "passage": 1, "quote": "usar una mochila con ruedas"},
        ],
    }
)


@pytest.fixture
def start(searcher, fake_client):
    def make(*replies, **settings):
        client = fake_client(*replies)
        http = TestClient(create_app(Settings(**settings), searcher, client))
        http.__enter__()
        started.append(http)
        return http, client

    started = []
    yield make
    for http in started:
        http.__exit__(None, None, None)


def test_ask_returns_the_answer_with_its_proof(start, model_reply):
    http, client = start(model_reply(ANSWER))
    body = http.post("/ask", json={"question": "¿Cuál es el máximo para la mochila y cada cuándo revisar las correas?"}).json()
    assert body["answered"] is True
    assert body["answer"] == "Máximo 5 kg. [1]"
    assert body["removed"] == 1  # "Usa ruedas." had an invented quote
    source = body["sources"][body["statements"][0]["source"] - 1]
    assert (source["guide"], source["page"]) == ("DEMO-002-26", 2)
    assert body["cost_usd"] > 0 and body["model"] == "claude-haiku-5-5"
    assert set(body["milliseconds"]) == {"search", "rerank", "model"}
    assert len(client.requests) == 1


def test_a_question_about_something_else_does_not_reach_the_model(start):
    http, client = start(RuntimeError("must not be called"))
    body = http.post("/ask", json={"question": "¿Quién ganó el mundial?"}).json()
    assert body["answered"] is False and body["sources"] == []
    assert client.requests == []


def test_search_never_calls_the_model(start):
    http, client = start(RuntimeError("must not be called"))
    body = http.post("/search", json={"question": "descanso visual de 20 segundos"}).json()
    assert body["confident"] is True
    assert body["sources"][0]["title"] == "Descanso visual frente a la pantalla"
    assert client.requests == []


def test_an_error_of_the_model_is_logged_and_not_shown(start, caplog):
    http, _ = start(RuntimeError("secret detail sk-ant-123"))
    caplog.set_level(logging.INFO)
    response = http.post("/ask", json={"question": "peso de la mochila"})
    assert response.status_code == 503
    assert "secret" not in response.text
    assert "secret detail" in caplog.text
    assert response.json()["detail"].split()[-1] in caplog.text  # the reference joins both


def test_an_unfinished_reply_is_a_bad_gateway(start, model_reply):
    http, _ = start(model_reply(ANSWER, stop_reason="max_tokens"))
    assert http.post("/ask", json={"question": "peso de la mochila"}).status_code == 502


@pytest.mark.parametrize("question", ["", "   ", "x" * 51])
def test_empty_and_long_questions_are_refused(start, question):
    http, client = start(RuntimeError("must not be called"), max_question_chars=50)
    assert http.post("/ask", json={"question": question}).status_code == 422
    assert client.requests == []


def test_there_is_a_limit_of_questions_per_minute(start):
    http, _ = start(RuntimeError("unused"), questions_per_minute=2)
    codes = [http.post("/search", json={"question": "mochila"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_the_log_has_the_cost_and_not_the_question(start, model_reply, caplog):
    http, _ = start(model_reply(ANSWER))
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    http.post("/ask", json={"question": "Mi paciente Juan lleva una mochila"})
    entry = json.loads(next(r.message for r in caplog.records if r.message.startswith("{")))
    assert entry["outcome"] == "answered" and entry["removed"] == 1 and entry["cost_usd"] > 0
    assert "Juan" not in caplog.text


def test_other_sites_cannot_call_the_api_unless_they_are_listed(start):
    origin = {"Origin": "https://example.com"}
    http, _ = start(RuntimeError("unused"))
    assert "access-control-allow-origin" not in http.get("/health", headers=origin).headers
    http, _ = start(RuntimeError("unused"), allowed_origins=("https://example.com",))
    assert http.get("/health", headers=origin).headers["access-control-allow-origin"] == "https://example.com"


def test_health_and_page(start):
    http, _ = start(RuntimeError("unused"))
    assert http.get("/health").json()["passages"] == 5
    assert "<title>" in http.get("/").text


def test_importing_the_server_loads_nothing(tmp_path, monkeypatch):
    """Version 1 opened the index and the models on import, and could delete the index."""
    import backend.main

    assert not hasattr(backend.main.app.state, "searcher")
