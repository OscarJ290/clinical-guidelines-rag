"""Small text helpers shared by the search and by the checks."""

from __future__ import annotations

import re
import unicodedata

# Words that appear in any question and say nothing about its subject.
STOPWORDS = frozenset(
    """
    a al algo ante antes aun aunque cada como con contra cual cuales cuando cuanto cuantos cuanta cuantas
    de debe debes deben del desde donde dos el ella en entre era es esa ese eso esta estan este esto fue ha
    hace hacen hacer hay la las le les lo los mas me mi muy ni no nos o otra otro para pero por porque puede
    pueden que quien se sea ser si sin sobre solo son su sus tan te tiene tienen tipo toda todo tu un una uno
    unos usa usan ya y
    """.split()
)


def plain(text: str) -> str:
    """Lowercase text without accents."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def search_terms(question: str) -> list[str]:
    """The words of a question that are worth looking for, once each and in order."""
    words = re.findall(r"[a-z0-9]+", plain(question))
    return list(dict.fromkeys(w for w in words if w not in STOPWORDS and (len(w) > 2 or w.isdigit())))


def letters(text: str) -> str:
    """Letters and digits only, to compare a quote with a passage that lost or gained spaces."""
    return re.sub(r"[^a-z0-9]", "", plain(text))


def guide_code(file: str) -> str:
    """IMSS-076-08-ER and IMSS-076-08-RR are two documents of the guideline IMSS-076-08."""
    return re.sub(r"[-_ ](ER|RR|EYR|GER|GRR)$", "", file, flags=re.IGNORECASE)
