"""How many passages start in the middle of a sentence? It reads the keyword index only.

    uv run python -m evals.measure_cuts

Passages are cut by size, so many of them begin with the end of a sentence. This counts
them, before and after KeywordIndex.complete, and counts how often the lost words include
a negation, which is when a cut can turn a recommendation into its opposite.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from contextlib import closing

from backend.config import Settings
from backend.keywords import _missing_start

MIDDLE = re.compile(r"\s*[a-záéíóúñ,;)]")
NEGATION = re.compile(r"\b(no|nunca|evitar|contraindicad\w*)\b", re.IGNORECASE)


def main() -> int:
    settings = Settings.from_env()
    with closing(sqlite3.connect(settings.keywords_db)) as db:
        texts = {row[:3]: row[3] for row in db.execute("SELECT file, page, position, text FROM passages")}
    before = after = negations = 0
    for (file, page, position), text in texts.items():
        previous = texts.get((file, page, position - 1))
        lost = _missing_start(previous, text) if previous else ""
        cut = bool(MIDDLE.match(text))
        before += cut
        after += bool(MIDDLE.match(lost + text))
        negations += cut and bool(NEGATION.search(lost))
    total = len(texts)
    print(f"{total} passages")
    print(f"start in the middle of a sentence: {before} ({100 * before / total:.0f}%), then {after} ({100 * after / total:.0f}%)")
    print(f"the lost words include a negation: {negations}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
