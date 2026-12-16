"""Tokenizer shared by BM25 and the offline hashing embedder."""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into
    is it its me my no not of on or our should so than that the their them then there these they this
    to was we were what when where which who why will with would you your""".split()
)


def stem(token: str) -> str:
    """Light plural stemming so 'biomarkers' matches 'biomarker' (the prototype's bug)."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
