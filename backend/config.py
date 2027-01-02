"""Settings, read from the environment or from a .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    chroma_dir: Path = Path("data/chroma_db")
    keywords_db: Path = Path("data/keywords.db")
    pdf_dir: Path = Path("data/pdfs")
    collection: str = "guias_medicas"
    model: str = "claude-haiku-5-5"
    rerank: bool = True
    # Below this score of the reranker the question is not answered. Measured, see evals.
    min_score: float = -5.0
    max_question_chars: int = 1000
    questions_per_minute: int = 20
    allowed_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        get = os.getenv
        return cls(
            chroma_dir=Path(get("CHROMA_DIR") or cls.chroma_dir),
            keywords_db=Path(get("KEYWORDS_DB") or cls.keywords_db),
            pdf_dir=Path(get("PDF_DIR") or cls.pdf_dir),
            model=get("ANTHROPIC_MODEL") or cls.model,
            rerank=(get("RERANK") or "on").strip().lower() not in ("off", "0", "false", "no"),
            questions_per_minute=int(get("QUESTIONS_PER_MINUTE") or cls.questions_per_minute),
            allowed_origins=tuple(o.strip() for o in (get("ALLOWED_ORIGINS") or "").split(",") if o.strip()),
        )
