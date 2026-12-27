"""HTTP API and web page.

POST /ask      question to answer, with its sources
POST /search   question to passages, without calling the model
GET  /health   what is loaded
GET  /         web page
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.answer import ModelError, write_answer
from backend.config import Settings
from backend.keywords import KeywordIndex, Passage
from backend.search import Searcher, SearchResult

log = logging.getLogger("uvicorn.error")
FRONTEND = Path(__file__).parent.parent / "frontend"


class Question(BaseModel):
    question: str = Field(min_length=1)


class Source(BaseModel):
    number: int
    guide: str
    title: str
    file: str
    page: int
    text: str


class Citation(BaseModel):
    text: str
    source: int
    quote: str


class SearchReply(BaseModel):
    sources: list[Source]
    confident: bool
    milliseconds: dict[str, int]


class AskReply(BaseModel):
    answered: bool
    answer: str
    statements: list[Citation]
    removed: int = Field(description="Statements taken out because their quote is not in the source")
    sources: list[Source]
    model: str | None = None
    cost_usd: float | None = None
    milliseconds: dict[str, int]


def load_searcher(settings: Settings) -> Searcher:
    from backend.models import Embedder, Reranker
    from backend.vectors import VectorIndex

    return Searcher(
        VectorIndex(settings.chroma_dir, settings.collection),
        KeywordIndex(settings.keywords_db),
        Embedder(),
        Reranker() if settings.rerank else None,
    )


def load_client():
    import anthropic

    return anthropic.Anthropic(timeout=60, max_retries=3)


def create_app(settings: Settings | None = None, searcher: Searcher | None = None, client=None) -> FastAPI:
    """Build the app. The tests pass their own searcher and client; the server loads the real ones."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.searcher = searcher or load_searcher(settings)
        app.state.client = client or load_client()
        yield

    app = FastAPI(title="Clinical guidelines RAG", lifespan=lifespan)
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["content-type"],
        )
    recent: dict[str, deque] = defaultdict(deque)

    def admit(request: Request, body: Question) -> str:
        """Check the question before any work is done for it."""
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Escribe una pregunta.")
        if len(question) > settings.max_question_chars:
            raise HTTPException(422, f"La pregunta puede tener hasta {settings.max_question_chars} caracteres.")
        now, times = time.monotonic(), recent[request.client.host if request.client else ""]
        while times and now - times[0] > 60:
            times.popleft()
        if len(times) >= settings.questions_per_minute:
            raise HTTPException(429, "Demasiadas preguntas en un minuto. Espera un momento.")
        times.append(now)
        return question

    def confident(result: SearchResult) -> bool:
        return bool(result.passages) and (result.score is None or result.score >= settings.min_score)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": settings.model, "rerank": settings.rerank, **app.state.searcher.keywords.count()}

    @app.post("/search")
    def search(body: Question, request: Request) -> SearchReply:
        result = app.state.searcher.search(admit(request, body))
        return SearchReply(
            sources=_sources(result.passages), confident=confident(result), milliseconds=result.milliseconds
        )

    @app.post("/ask")
    def ask(body: Question, request: Request) -> AskReply:
        question = admit(request, body)
        request_id = uuid.uuid4().hex[:8]
        result = app.state.searcher.search(question)
        times = dict(result.milliseconds)
        reply = AskReply(answered=False, answer="", statements=[], removed=0, sources=[], milliseconds=times)
        entry = {"request": request_id, "score": result.score}

        if not confident(result):
            # Nothing in the guidelines looks like the question: do not pay for an answer.
            reply.answer = "Las guías no parecen hablar de eso. Intenta con el nombre de la enfermedad o del tratamiento."
            _log(entry | {"outcome": "off_topic", "ms": times})
            return reply

        started = time.perf_counter()
        try:
            answer = write_answer(app.state.client, settings.model, question, result.passages)
        except Exception as exc:
            # The reason goes to the log. The user gets a message without internal details.
            log.error("request %s: %s: %s", request_id, type(exc).__name__, exc)
            detail = "El modelo no pudo responder. Intenta de nuevo en un momento."
            raise HTTPException(502 if isinstance(exc, ModelError) else 503, f"{detail} Referencia: {request_id}") from exc
        times["model"] = round(1000 * (time.perf_counter() - started))

        reply.answered, reply.answer = answer.answered, answer.text
        reply.statements = [Citation(text=s.text, source=s.passage, quote=s.quote) for s in answer.statements]
        reply.removed = len(answer.unsupported)
        reply.sources = _sources(result.passages)
        reply.model, reply.cost_usd, reply.milliseconds = answer.model, answer.cost_usd, times
        _log(
            entry
            | {
                "outcome": "answered" if answer.answered else "not_found",
                "statements": len(answer.statements),
                "removed": len(answer.unsupported),
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                "cost_usd": answer.cost_usd,
                "ms": times,
            }
        )
        return reply

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(FRONTEND / "index.html")

    app.mount("/", StaticFiles(directory=FRONTEND), name="static")
    return app


def _sources(passages: list[Passage]) -> list[Source]:
    return [
        Source(number=n, guide=p.guide, title=p.title, file=p.file, page=p.page, text=p.text)
        for n, p in enumerate(passages, start=1)
    ]


def _log(entry: dict) -> None:
    """One JSON line per question. The question itself is not logged: it can be about a patient."""
    log.info(json.dumps(entry))


app = create_app()
