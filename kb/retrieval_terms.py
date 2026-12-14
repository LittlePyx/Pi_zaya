"""Per-library aliases for local matching. Never insert private aliases into prompts or citations."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path

from kb.store import atomic_write_json

_FILE = "retrieval_terms.json"
_LOCK = threading.RLock()
_MAX_BYTES = 256 * 1024
_MAX_GROUPS = 128
_MAX_TERMS = 6
_MAX_CHARS = 80


class StaleTermsError(ValueError):
    """Another editor changed this library's terms."""


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _normalize(groups: object) -> list[list[str]]:
    if not isinstance(groups, list) or len(groups) > _MAX_GROUPS:
        raise ValueError("invalid group count")
    seen: set[str] = set()
    result = []
    for raw in groups:
        if not isinstance(raw, list) or not 2 <= len(raw) <= _MAX_TERMS:
            raise ValueError("invalid alias count")
        group = []
        for value in raw:
            if not isinstance(value, str) or any(unicodedata.category(ch).startswith("C") for ch in value):
                raise ValueError("invalid alias")
            term = _clean(value)
            if not (2 <= len(term) <= _MAX_CHARS and any(c.isalpha() for c in term)):
                raise ValueError("invalid alias length or letters")
            if re.search(r"[|<>]|://", term) or term.casefold() in seen:
                raise ValueError("invalid or duplicate alias")
            seen.add(term.casefold())
            group.append(term)
        result.append(group)
    return result


def read_terms(db_dir: Path) -> dict:
    path = Path(db_dir) / _FILE
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except FileNotFoundError:
        raw = None
    groups = []
    if raw is not None:
        if len(raw) > _MAX_BYTES:
            raise ValueError("term file too large")
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("unsupported term format")
        groups = _normalize(data.get("groups"))
    revision = hashlib.sha256(json.dumps(groups, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {"groups": groups, "revision": revision}


def save_terms(db_dir: Path, groups: list[list[str]], revision: str) -> dict:
    payload = {"version": 1, "groups": _normalize(groups)}
    path = Path(db_dir) / _FILE
    with _LOCK:
        if read_terms(db_dir)["revision"] != revision:
            raise StaleTermsError("term list changed")
        atomic_write_json(path, payload)
        return read_terms(db_dir)


def literal_term_pattern(word: str, *, passage: bool = False) -> re.Pattern[str]:
    """Keep English abbreviations out of longer words, also in mixed Chinese text."""
    left = r"(?<![A-Za-z0-9_])" if word[0].isascii() and word[0].isalnum() else ""
    right = r"(?![A-Za-z0-9_])" if word[-1].isascii() and word[-1].isalnum() else ""
    # Only when looking for a phrase in prose, allow "detector arrays"
    # for "detector array". Never broaden abbreviation or glossary lookup.
    regular_noun = not word.lower().endswith("s") and re.search(r"\s[a-zA-Z]{4,}$", word)
    plural = "s?" if passage and regular_noun else ""
    # A visual line break in PDF prose is still a word separator.
    surface = r"\s+".join(map(re.escape, word.split())) if passage else re.escape(word)
    return re.compile(left + surface + plural + right, re.I)


@lru_cache(maxsize=8)
def _rules(groups: tuple[tuple[str, ...], ...]):
    # Literal matching with boundaries for Latin abbreviations. Chinese text
    # need not be separated by spaces. Longer phrases win overlapping matches.
    rules = []
    for group in groups:
        for word in group:
            rules.append((literal_term_pattern(word), word, group))
    return sorted(rules, key=lambda rule: -len(rule[1]))


def local_term_expansion(db_dir: Path | str | None, query: str) -> tuple[list[str], bool]:
    """Return a bounded set of local-only terms without recursive expansion."""
    if not db_dir or not query:
        return [], False
    try:
        groups = read_terms(Path(db_dir))["groups"]
    except (OSError, ValueError, RecursionError):
        return [], False  # A damaged optional file must not disable ordinary retrieval.
    if not groups:
        return [], False
    surface = _clean(re.split(r"(?im)^QUERY SCOPE:", query[:4096], maxsplit=1)[0])
    used: set[tuple[str, ...]] = set()
    occupied: list[tuple[int, int]] = []
    aliases: list[list[str]] = []
    for pattern, word, group in _rules(tuple(tuple(row) for row in groups)):
        if group in used:
            continue
        hit = next((m for m in pattern.finditer(surface)
                    if not any(a < m.end() and b > m.start() for a, b in occupied)), None)
        if not hit:
            continue
        used.add(group)
        occupied.append(hit.span())
        aliases.append([alias for alias in group if alias != word])
        if len(aliases) >= 4:
            break
    # Keep each query focused. All configured alternatives can participate.
    variants = [" ".join(row[i] for row in aliases if i < len(row))
                for i in range(max((len(row) for row in aliases), default=0))]
    return variants, (0, len(surface)) in occupied


def local_term_queries(db_dir: Path | str | None, query: str) -> list[str]:
    return local_term_expansion(db_dir, query)[0]


_GENERIC_CONTEXT_RE = re.compile(
    r"(?:请问|如何|怎么|怎样|为什么|为何|既然|什么|哪些|哪个|多少|是否|能否|测量|定义|解释|介绍|意思|含义|"
    r"\b(?:what|how|why|which|where|when|is|are|was|were|does|do|did|the|a|an|of|in|on|for|to|measure|define)\b|"
    r"[\s?？。！!，,、：:;；\"'“”‘’()（）\[\]])+",
    re.I,
)


def local_contextual_term_queries(db_dir: Path | str | None, query: str) -> list[str]:
    """Generate in-context substituted variants when the query also carries specific anchor terms."""
    if not db_dir or not query:
        return []
    try:
        groups = read_terms(Path(db_dir))["groups"]
    except (OSError, ValueError, RecursionError):
        return []
    if not groups:
        return []
    surface = _clean(re.split(r"(?im)^QUERY SCOPE:", query[:4096], maxsplit=1)[0])
    if not surface:
        return []
    used: set[tuple[str, ...]] = set()
    matches: list[tuple[int, int, list[str]]] = []
    for pattern, word, group in _rules(tuple(tuple(row) for row in groups)):
        if group in used:
            continue
        hit = next(
            (m for m in pattern.finditer(surface) if not any(a < m.end() and b > m.start() for a, b, _ in matches)),
            None,
        )
        if not hit:
            continue
        used.add(group)
        matches.append((hit.start(), hit.end(), [alias for alias in group if alias != word]))
        if len(matches) >= 4:
            break
    if not matches:
        return []
    matches.sort(key=lambda item: item[0])
    # Check whether non-matched text carries real anchor context (e.g. "SPAD", "弱光", numbers/units).
    remainder_parts: list[str] = []
    cursor = 0
    for start, end, _ in matches:
        remainder_parts.append(surface[cursor:start])
        cursor = end
    remainder_parts.append(surface[cursor:])
    remainder = _GENERIC_CONTEXT_RE.sub("", " ".join(remainder_parts)).strip()
    if len(remainder) < 2:
        return []
    out: list[str] = []
    max_alts = min(2, max((len(alts) for _, _, alts in matches), default=0))
    for alt_idx in range(max_alts):
        pieces: list[str] = []
        pos = 0
        for start, end, alts in matches:
            pieces.append(surface[pos:start])
            chosen = alts[alt_idx] if alt_idx < len(alts) else alts[0]
            need_left_space = bool(pieces[-1] and pieces[-1][-1].isalnum() and chosen[0].isascii() and chosen[0].isalnum())
            need_right_space = bool(end < len(surface) and surface[end].isalnum() and chosen[-1].isascii() and chosen[-1].isalnum())
            pieces.append((" " if need_left_space else "") + chosen + (" " if need_right_space else ""))
            pos = end
        pieces.append(surface[pos:])
        candidate = _clean("".join(pieces))
        if candidate and candidate.casefold() != surface.casefold() and candidate not in out:
            out.append(candidate)
    return out


def active_terms_dir(db_dir: Path | str | None = None) -> Path:
    """An explicitly bound request takes priority over the process default."""
    return Path(db_dir or os.environ.get("KB_DB_DIR", "").strip() or Path(__file__).resolve().parents[1] / "db")


def load_term_groups(db_dir: Path | str | None) -> list[list[str]]:
    if not db_dir:
        return []
    try:
        return list(read_terms(Path(db_dir))["groups"])
    except (OSError, ValueError, RecursionError):
        return []
