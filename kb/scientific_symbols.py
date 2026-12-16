"""Sparse matching of explicit delta quantities and Latin subscripted variables.

Only the search key is normalized. A candidate and its displayed sentence
keep the actual source string, including units and mathematical signs.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
import math
import re


_MARKS = re.compile(r"[_Δ∆δ]|\\(?:Delta|delta)")
_SYMBOL = re.compile(
    r"(?<![A-Za-z0-9_\\Δ∆δ])"
    r"(?:(?P<delta>[Δ∆δ]|\\(?:Delta|delta)(?![A-Za-z]))[ \t]{0,5}(?:\\[ ,;!][ \t]{0,5})?(?:\$[ \t]{0,5})?)?"
    r"(?P<letter>[A-Za-z])"
    r"(?:_(?:\{(?:\\(?:mathrm|text)\{([A-Za-z0-9]{1,10})\}|(?:\\rm\s+)?([A-Za-z0-9]{1,10}))\}"
    r"|([A-Za-z0-9]{1,10}))|(?(delta)([a-z]{2,9})?|(?!)))"
    r"(?![A-Za-z0-9_'’′²³⁰¹⁴-⁹]|\$?[ \t]*[\^_])"
)


@dataclass(frozen=True)
class Symbol:
    delta: str
    letter: str
    index: str

    def terms(self) -> set[str]:
        """Only posting lists which could contain the exact spelling."""
        base, suffix = self.letter.lower(), self.index.lower()
        if not suffix:
            return {base}
        tokens = {base + "_", base + "_" + suffix}
        if self.delta:
            tokens.add(base + suffix)
        return tokens


def symbol_occurrences(text: str) -> Iterator[tuple[Symbol, int]]:
    if not _MARKS.search(text):
        return
    for found in _SYMBOL.finditer(text):
        delta, base, tex, sub, plain, joined = found.groups()
        if joined and not base.isupper():
            continue
        op = "" if not delta else "δ" if delta in ("δ", r"\delta") else "Δ"
        yield Symbol(op, base, tex or sub or plain or joined or ""), found.start()


def requested_symbols(query: str) -> tuple[Symbol, ...]:
    if len(query) > 1600 or not _MARKS.search(query):
        return ()
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    symbols = dict.fromkeys(item for item, _ in symbol_occurrences(prompt))
    return tuple(symbols) if len(symbols) <= 4 else ()


def add_symbol_scores(scores, symbols, chunks, index, postings) -> None:
    """One extra Okapi term per distinct symbol, with positive smoothed IDF."""
    terms = set().union(*(s.terms() for s in symbols))
    positions = (postings.rows(terms) if postings is not None else range(len(chunks)))
    matches = {s: {} for s in symbols}
    for i in positions:
        row = chunks[i]
        if (row.get("meta") or {}).get("evidence_ready") is False:
            continue
        counts = Counter(s for s, _ in symbol_occurrences(str(row.get("text") or "")) if s in matches)
        for symbol, count in counts.items():
            matches[symbol][i] = count
    for rows in matches.values():
        weight = math.log((index.corpus_size + 1) / (len(rows) + .5))
        for i, freq in rows.items():
            norm = index.k1 * (1 - index.b + index.b * index.doc_len[i] / index.avgdl)
            scores[i] += weight * freq * (index.k1 + 1) / (freq + norm)
