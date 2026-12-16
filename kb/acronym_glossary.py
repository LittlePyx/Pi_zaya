from __future__ import annotations

import re
from typing import Any
import unicodedata

_CONNECTOR_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "based",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "the",
    "to",
    "under",
    "using",
    "via",
    "with",
    "without",
}

_REJECTED_ACRONYMS = {
    "eq",
    "eqs",
    "fig",
    "figs",
    "sec",
    "secs",
    "tab",
    "ref",
    "refs",
    "usa",
    "uk",
    "eu",
    "phd",
    "ieee",
    "cvpr",
    "iccv",
    "eccv",
    "neurips",
    "icml",
    "iclr",
    "aaai",
    "ii",
    "iii",
    "iv",
    "vi",
    "vii",
    "viii",
    "ix",
}

# Start from the literal bracket in either direction. A definition can
# have arbitrary whitespace before it, but its token spans at most 12 chars.
_PAREN_ACR_RE = re.compile(r"\(\s*([A-Za-z0-9][A-Za-z0-9\-]{1,11})\s*\)")
_PAREN_PHRASE_RE = re.compile(r"\(\s*([A-Za-z][A-Za-z0-9/\-\s]{4,110})\s*\)")
_PRECEDING_ACR = re.compile(r"(?<![A-Za-z0-9\-])([A-Za-z0-9][A-Za-z0-9\-]{1,11})\Z")
_INITIAL_SPLIT = re.compile(r"[/\-]+")
_NON_TERM = re.compile(r"[^A-Za-z0-9]")
_HYPHENS = re.compile(r"[\u2010-\u2015]")
_PREFIX_BREAK = re.compile(r"[.!?;:\n()\[\]]")


def _is_candidate_acronym(raw: str) -> bool:
    acr = str(raw or "").strip().strip("-")
    if len(acr) < 2 or len(acr) > 11:
        return False
    low = acr.lower()
    if low in _REJECTED_ACRONYMS:
        return False
    alpha_chars = [ch for ch in acr if ch.isalpha()]
    if len(alpha_chars) < 2:
        return False
    upper_count = sum(1 for ch in acr if ch.isupper())
    # Must contain >= 2 uppercase letters (e.g. FLIM, iISM, s2ISM, NAFNet, SS-OCT, 3DGS)
    if upper_count < 2:
        return False
    # Reject pure year-like or citation-like tokens
    if re.fullmatch(r"[A-Za-z]+\d{4}", acr):
        return False
    return True


def _subword_initials(words: list[str]) -> list[str]:
    """Split hyphenated/slash words into candidate initial characters per word."""
    out: list[str] = []
    for w in words:
        for part in _INITIAL_SPLIT.split(w):
            p = part.strip(".,;:'\"")
            if not p:
                continue
            out.append(p)
    return out


def _phrase_aligns_with_acronym(words: list[str], acronym: str) -> bool:
    acr_clean = _NON_TERM.sub("", acronym).lower()
    if len(acr_clean) < 2:
        return False
    parts = _subword_initials(words)
    content_parts = [p for p in parts if p.lower() not in _CONNECTOR_WORDS]
    if len(content_parts) < 2 or len(content_parts) > len(acr_clean) + 2:
        return False

    n_parts = len(parts)
    n_acr = len(acr_clean)
    memo: set[tuple[int, int, int]] = set()

    def _dfs(idx: int, pos: int, matched_words: int) -> bool:
        state = (idx, pos, matched_words)
        if state in memo:
            return False
        if idx == n_parts:
            return pos == n_acr and matched_words >= 2
        part = parts[idx]
        p_low = part.lower()
        is_conn = p_low in _CONNECTOR_WORDS

        if pos < n_acr:
            max_take = min(3, len(part), n_acr - pos)
            for take in range(1, max_take + 1):
                if p_low[:take] == acr_clean[pos : pos + take]:
                    if _dfs(idx + 1, pos + take, matched_words + 1):
                        return True
            if not is_conn:
                idx_in_word = p_low.find(acr_clean[pos], 1)
                if idx_in_word > 0 and (part[idx_in_word].isupper() or part[idx_in_word].isdigit()):
                    if _dfs(idx + 1, pos + 1, matched_words + 1):
                        return True

        if is_conn and _dfs(idx + 1, pos, matched_words):
            return True

        memo.add(state)
        return False

    return _dfs(0, 0, 0)


def _find_matching_trailing_span(prefix_phrase: str, acronym: str) -> str:
    raw_words = [w.strip(".,;:'\"[]") for w in prefix_phrase.split() if w.strip(".,;:'\"[]")]
    if len(raw_words) < 2:
        return ""
    acr_len = len(_NON_TERM.sub("", acronym))
    max_window = min(len(raw_words), acr_len + 3)
    for win in range(2, max_window + 1):
        cand_words = raw_words[-win:]
        if cand_words[0].lower() in _CONNECTOR_WORDS:
            continue
        if _phrase_aligns_with_acronym(cand_words, acronym):
            return " ".join(cand_words)
    return ""


def extract_acronym_pairs_from_text(text: str) -> list[tuple[str, str]]:
    """Return verified `(acronym, full_phrase)` pairs defined in academic prose."""
    src = unicodedata.normalize("NFKC", str(text or ""))
    if "(" not in src or ")" not in src:
        return []
    src = _HYPHENS.sub("-", src)

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for m in _PAREN_ACR_RE.finditer(src):
        acr = m.group(1).strip()
        if acr.endswith("s") and len(acr) >= 4 and acr[:-1].isupper():
            acr = acr[:-1]
        if not _is_candidate_acronym(acr):
            continue
        prefix_window = src[max(0, m.start() - 140) : m.start()].rstrip()
        # Stop at sentence/clause boundaries before the definition span
        prefix_tail = _PREFIX_BREAK.split(prefix_window)[-1].strip()
        if not prefix_tail:
            continue
        matched_phrase = _find_matching_trailing_span(prefix_tail, acr)
        if not matched_phrase:
            continue
        key = (acr.lower(), matched_phrase.lower())
        if key not in seen:
            seen.add(key)
            pairs.append((acr, matched_phrase))

    for m in _PAREN_PHRASE_RE.finditer(src):
        end = m.start()
        while end and src[end-1].isspace():
            end -= 1
        candidate = _PRECEDING_ACR.search(src, max(0, end-12), end)
        if not candidate:
            continue
        acr, inner_phrase = candidate[1], m[1].strip()
        if not _is_candidate_acronym(acr):
            continue
        words = [w.strip(".,;:'\"[]") for w in inner_phrase.split() if w.strip(".,;:'\"[]")]
        if len(words) < 2 or len(words) > 9 or words[0].lower() in _CONNECTOR_WORDS:
            continue
        if _phrase_aligns_with_acronym(words, acr):
            clean_phrase = " ".join(words)
            key = (acr.lower(), clean_phrase.lower())
            if key not in seen:
                seen.add(key)
                pairs.append((acr, clean_phrase))

    return pairs


def build_corpus_acronym_glossary(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    acr_to_phrases: dict[str, list[str]] = {}
    acr_display: dict[str, str] = {}
    phrase_to_acr: dict[str, str] = {}

    for chunk in chunks or []:
        if not isinstance(chunk, dict):
            continue
        meta = chunk.get("meta") if isinstance(chunk.get("meta"), dict) else {}
        if meta.get("evidence_ready") is False:
            continue
        txt = str(chunk.get("text") or "")
        if "(" not in txt:
            continue
        for acr, phrase in extract_acronym_pairs_from_text(txt):
            acr_low = acr.lower()
            phrase_low = phrase.lower()
            acr_display.setdefault(acr_low, acr)
            existing = acr_to_phrases.setdefault(acr_low, [])
            if all(p.lower() != phrase_low for p in existing) and len(existing) < 3:
                existing.append(phrase)
            phrase_to_acr.setdefault(phrase_low, acr)

    return {
        "acr_to_phrases": acr_to_phrases,
        "acr_display": acr_display,
        "phrase_to_acr": phrase_to_acr,
    }


def expand_query_with_acronym_glossary(query: str, glossary: dict[str, Any], *, max_variants: int = 2) -> list[str]:
    q = unicodedata.normalize("NFKC", str(query or "")).strip()
    if not q or not glossary:
        return []
    q_norm = _HYPHENS.sub("-", q)
    q_low = q_norm.lower()

    acr_to_phrases: dict[str, list[str]] = glossary.get("acr_to_phrases") or {}
    phrase_to_acr: dict[str, str] = glossary.get("phrase_to_acr") or {}
    if not acr_to_phrases and not phrase_to_acr:
        return []

    expansions: list[str] = []
    seen: set[str] = set()

    # 1. Acronym in query -> expand to full phrase defined in corpus
    for tok_m in re.finditer(r"(?<![A-Za-z0-9\-])([A-Za-z0-9][A-Za-z0-9\-]{1,11})(?![A-Za-z0-9\-])", q_norm):
        raw_tok = tok_m.group(1)
        tok_low = raw_tok.lower()
        if tok_low.endswith("s") and tok_low not in acr_to_phrases and tok_low[:-1] in acr_to_phrases:
            tok_low = tok_low[:-1]
        phrases = acr_to_phrases.get(tok_low)
        if not phrases:
            continue
        # Avoid firing on an all-lowercase common English word unless the glossary acronym itself is mixed-case (e.g. iISM, s2ISM)
        if raw_tok.islower() and not any(ch.isdigit() for ch in raw_tok):
            canonical_acr = str((glossary.get("acr_display") or {}).get(tok_low) or "")
            if canonical_acr.isupper() and len(raw_tok) <= 3:
                continue
        for phrase in phrases[:1]:
            if phrase.lower() in q_low:
                continue
            substituted = (q_norm[: tok_m.start()] + phrase + q_norm[tok_m.end() :]).strip()
            if substituted.lower() not in seen:
                seen.add(substituted.lower())
                expansions.append(substituted)
        if len(expansions) >= max_variants:
            return expansions[:max_variants]

    # 2. Full phrase in query -> expand to corpus acronym
    for phrase_low, acr in phrase_to_acr.items():
        if len(phrase_low) < 12 or phrase_low not in q_low:
            continue
        if re.search(rf"(?<![a-z0-9\-]){re.escape(acr.lower())}(?![a-z0-9\-])", q_low):
            continue
        substituted = re.sub(re.escape(phrase_low), acr, q_norm, count=1, flags=re.I).strip()
        if substituted.lower() not in seen:
            seen.add(substituted.lower())
            expansions.append(substituted)
        if len(expansions) >= max_variants:
            break

    return expansions[:max_variants]
