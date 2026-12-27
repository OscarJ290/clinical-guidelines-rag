"""Search from the terminal, without the model and without a key.

    uv run python -m scripts.try_search "¿Cómo se trata la hipertensión en el adulto mayor?"
"""

from __future__ import annotations

import sys

from backend.config import Settings
from backend.main import load_searcher


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print(__doc__)
        return 2
    settings = Settings.from_env()
    result = load_searcher(settings).search(question)
    for number, p in enumerate(result.passages, start=1):
        print(f"{number}. {p.guide}, page {p.page}: {p.title}")
        print(f"   {' '.join(p.text.split())[:200]}\n")
    score = "off" if result.score is None else f"{result.score:.2f}"
    print(f"Reranker score: {score}. Milliseconds: {result.milliseconds}")
    if result.score is not None and result.score < settings.min_score:
        print(f"Below {settings.min_score}: the API would say that the guidelines do not cover this.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
