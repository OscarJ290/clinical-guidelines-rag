"""Find the title of a guideline, so a person sees a name and not only a code.

Two places have it: the header that repeats on every page, and the cover. Covers are
hard to read by a program: some have shadowed letters that the PDF stores four times
("infección nfección nfección"), and some glue words together. So every candidate gets
a score of how broken it looks, and the cleanest one wins.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from backend.text import guide_code

OVERRIDES = Path(__file__).parent / "title_overrides.json"
LOW, UP = "a-záéíóúüñ", "A-ZÁÉÍÓÚÜÑ"

NOISE = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"cat[aá]logo\s*maestro[\s\S]*?:",
        r"gu[ií]as?\s*de\s*pr[aá]ctica\s*cl[ií]nica",
        r"(resumen\s*de\s*)?evidencias\s*y\s*recomendacion\w*",
        r"gu[ií]a\s*de\s*referencia\s*r[aá]pida|referencia\s*r[aá]pida",
        r"n[uú]mero\s*de\s*registro\s*:?",
        r"\b(IMSS|SSA|SS|ISSSTE|DIF|SEDENA|SEMAR)\s*[-–]+\s*[\dx#]{2,3}\s*[-–]+\s*[\dx#]{2}(\s*[-–]\s*(ER|RR))?",
        r"\bS\s*[-–]+\s*\d{3}\s*[-–]+\s*\d{2}\b|[<(]\s*instituci[oó]n\s*[>)].*",
        r"\bgpc|gpc\b|\bcentec\b|\bcenetec\b|director\s*general|actualizaci[oó]n\s*\d*",
    )
]
# Where the title ends and the legal page or the body begins.
END = re.compile(
    r"av[e.]*\s*(paseo\s*de\s*la\s*)?reforma|publicado\s*por|editor\s*general|isbn|copyright|www\."
    r"|evidencia\s*/\s*recomendaci[oó]n|nivel\s*/\s*grado|esta\s*gu[ií]a\s*puede|ce?i?e\s*-?\s*10",
    re.IGNORECASE,
)
NOT_A_TITLE = re.compile(
    r"hospital\s*de\b|laboratorio|coordinador|----|gu[ií]a de pr|descargad|definici[oó]n|¿|espacio para"
    r"|\b\d\.\d|encuadern|reforma",
    re.IGNORECASE,
)


def clean_title(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\xa0", " "))
    text = END.split(text)[0]
    for pattern in NOISE:
        text = pattern.sub(" ", text)
    # Glued words: "delNEUROBLASTOMA", "yTratamiento", "CRÓNICAen" and "CRÓNICAEn".
    text = re.sub(f"(?<=[{LOW}])(?=[{UP}]{{3}}|[{UP}][{LOW}])", " ", text)
    text = re.sub(f"(?<=[{UP}]{{3}})(?=(?:[Ee]n|[Dd]el?|[Ll][ao]s?|[Cc]on|[Pp]or|[Pp]ara)\\b)", " ", text)
    text = re.sub(r"(?<=[,;:])(?=\S)", " ", text)
    text = _once(" ".join(text.split()))
    text = re.sub(r"^\d{1,3}\s+|\s+\d{1,4}$", "", text)
    text = text.strip(" .:-–")[:220]
    return text[:1].upper() + text[1:]


def running_title(pages: list[str]) -> str:
    """The longest text that starts at least a third of the pages."""
    starts = [re.sub(r"^\d{1,3}\s+", "", " ".join(p.replace("\xa0", " ").split())) for p in pages]
    if len(starts) < 5:
        return ""
    best = ""
    for size in range(20, 220, 2):
        counts = Counter(s[:size].casefold() for s in starts if len(s) >= size)
        if not counts:
            break
        start, times = counts.most_common(1)[0]
        if times < max(4, len(starts) * 0.35):
            break
        best = next(s[:size] for s in starts if s[:size].casefold() == start)
    return clean_title(best)


def best_title(candidates: list[str]) -> str:
    """The candidate that looks least broken; the first one when they tie."""
    usable = [c for c in candidates if len(c) >= 10]
    return min(usable, key=_mess, default="")


def read_titles(documents: dict[str, list[str]]) -> dict[str, str]:
    """Return a title for each guideline code. documents: file name to the text of its pages."""
    candidates: dict[str, list[str]] = {}
    for file, pages in sorted(documents.items()):
        if pages:
            found = candidates.setdefault(guide_code(file), [])
            found += [running_title(pages[1:]), clean_title(pages[0])]
    titles = {code: best_title(found) or code for code, found in candidates.items()}
    overrides = json.loads(OVERRIDES.read_text(encoding="utf-8"))
    return titles | {code: title for code, title in overrides.items() if code in titles}


def _once(text: str) -> str:
    """Drop immediate repetitions: "Tratamiento de Tratamiento de la rinitis"."""
    words, out, i = text.split(), [], 0
    low = [w.casefold() for w in words]
    while i < len(words):
        for size in range(min(30, (len(words) - i) // 2), 0, -1):
            if low[i : i + size] == low[i + size : i + 2 * size]:
                i += size
                break
        else:
            if not (out and len(words[i]) > 2 and out[-1].casefold() != low[i] and out[-1].casefold().endswith(low[i])):
                out.append(words[i])
            i += 1
    return " ".join(out)


def _mess(title: str) -> float:
    words = title.casefold().split()
    lonely = sum(len(w) == 1 and w not in "yoea123" for w in words)
    glued = len(re.findall(f"[{LOW}](?=[{UP}])", title))
    tripled = len(re.findall(r"([^\W\d])\1\1", title.casefold()))
    repeated = len(words) - len(set(words)) - sum(words.count(w) - 1 for w in set(words) if len(w) < 4)
    return 5 * bool(NOT_A_TITLE.search(title)) + 2 * tripled + lonely + glued + repeated + 3 * (len(title) > 190)
