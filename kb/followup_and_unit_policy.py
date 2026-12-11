from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_FOLLOWUP_ANAPHORA_RE = re.compile(
    r"(\bthis\s+(?:paper|article|study|work|review)\b|"
    r"\bthat\s+(?:(?:\d{4}\s+)?(?:paper|article|study|work|review))\b|"
    r"\bthe\s+(?:first|second|third|former|latter)\s+(?:paper|article|study|work|review)?\b|"
    r"\b(?:mentioned\s+above|in\s+the\s+previous\s+(?:turn|answer)|in\s+\[\d{1,2}\])\b|"
    r"这篇文章|那篇文章|这篇论文|那篇论文|本文|这篇文献|那篇文献|文中|文里|文章里|论文里|"
    r"这篇综述|那篇综述|那篇\s*\d{4}\s*[^\n，。？?]{0,12}(?:综述|论文|文章|文献)|"
    r"刚才(?:那篇|这篇|提到的|说的)|上一轮|上文提到的|"
    r"第[一二三123]篇(?:论文|文献|文章|工作)?|前者|后者|"
    r"(?:刚才|上面|其中)(?:的|提到的)?\s*\[\d{1,2}\]|"
    r"其中的?\s*(?:图|表|公式|第\s*[一二三四1234]\s*(?:个|种|条)))",
    flags=re.IGNORECASE,
)

_EXPLICIT_FULL_DOC_RE = re.compile(
    r"(\.(?:pdf|md)\b|"
    r"\b[A-Za-z]{2,18}-\d{4}[-_ ][A-Za-z0-9][A-Za-z0-9 _\-]{4,}|"
    r"《[^》]{8,}》)",
)

_CITE_BRACKET_INDEX_RE = re.compile(r"\[(\d{1,2})\]")
_YEAR_HINT_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

_ORDINAL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"(?:第一篇|第\s*1\s*篇|\bthe\s+first\s+(?:paper|article|study|work|review)\b|前者|\bthe\s+former\b)", re.I), 0),
    (re.compile(r"(?:第二篇|第\s*2\s*篇|\bthe\s+second\s+(?:paper|article|study|work|review)\b|后者|\bthe\s+latter\b)", re.I), 1),
    (re.compile(r"(?:第三篇|第\s*3\s*篇|\bthe\s+third\s+(?:paper|article|study|work|review)\b)", re.I), 2),
)

_VENUE_KEYWORDS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("综述", "review", "survey"), ("review", "prospects", "advances and challenges", "12 years on", "brief review")),
    (("optics express", "oe"), ("oe-", "optics express")),
    (("nature photonics", "natphoton", "nat. photon"), ("natphoton", "nature photonics")),
    (("science advances", "sciadv"), ("sciadv", "science advances")),
    (("laser & photonics", "laser photonics", "lpr"), ("lpr-", "laser")),
    (("cvpr",), ("cvpr",)),
    (("eccv",), ("eccv",)),
    (("iccv",), ("iccv",)),
    (("icip",), ("icip",)),
)


def needs_conversational_followup_resolution(prompt: str) -> bool:
    q = str(prompt or "").strip()
    if not q:
        return False
    if _EXPLICIT_FULL_DOC_RE.search(q):
        return False
    return bool(_FOLLOWUP_ANAPHORA_RE.search(q))


def _clean_source_hint_name(raw_source_path: str) -> str:
    src = str(raw_source_path or "").strip()
    if not src:
        return ""
    p = Path(src)
    cand0 = re.sub(r"\.en\.md$", ".pdf", p.name, flags=re.IGNORECASE)
    cand1 = re.sub(r"\.en$", "", p.stem, flags=re.IGNORECASE)
    for cand in (cand0, cand1, p.name, p.stem):
        s = str(cand or "").strip()
        if s:
            return s
    return ""


def _distinct_sources_from_hits(hits: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        src = str(meta.get("source_path") or "").strip()
        hint = _clean_source_hint_name(src)
        if not hint:
            continue
        key = hint.casefold()
        if key in seen:
            continue
        seen.add(key)
        title = str(meta.get("title") or meta.get("source_name") or hint)
        text_preview = str(hit.get("text") or "")[:240]
        out.append(
            {
                "hint": hint,
                "blob": f"{hint} {title} {text_preview}".lower(),
            }
        )
    return out


def resolve_conversational_followup_hint(
    prompt: str,
    ordered_ref_records: list[dict[str, Any]],
) -> str:
    """Resolve deictic follow-ups (ordinals, [n], year/venue/review cues) against recent message refs."""
    q = str(prompt or "").strip()
    if not q or not ordered_ref_records:
        return ""
    q_low = q.lower()

    for rec in ordered_ref_records:
        if not isinstance(rec, dict):
            continue
        hits = rec.get("hits")
        if not isinstance(hits, list) or not hits:
            continue
        valid_hits = [h for h in hits if isinstance(h, dict)]
        if not valid_hits:
            continue

        # 1. Explicit [n] citation index reference (1-based)
        cite_m = _CITE_BRACKET_INDEX_RE.search(q)
        if cite_m:
            idx = int(cite_m.group(1)) - 1
            if 0 <= idx < len(valid_hits):
                meta = valid_hits[idx].get("meta") if isinstance(valid_hits[idx].get("meta"), dict) else {}
                hint = _clean_source_hint_name(str(meta.get("source_path") or ""))
                if hint:
                    return hint

        distinct_docs = _distinct_sources_from_hits(valid_hits)
        if not distinct_docs:
            continue

        # 2. Explicit ordinal reference (first / second / third / former / latter)
        for pattern, ord_idx in _ORDINAL_PATTERNS:
            if pattern.search(q):
                if 0 <= ord_idx < len(distinct_docs):
                    return distinct_docs[ord_idx]["hint"]
                if ord_idx == 1 and len(distinct_docs) >= 1:
                    return distinct_docs[-1]["hint"]

        # 3. Year / venue / review-genre attribute scoring across distinct prior-turn papers
        years = _YEAR_HINT_RE.findall(q)
        best_hint = ""
        best_score = 0
        for doc in distinct_docs:
            score = 0
            blob = doc["blob"]
            for yr in years:
                if yr in blob:
                    score += 4
            for triggers, targets in _VENUE_KEYWORDS:
                if any(trig in q_low for trig in triggers):
                    if any(tgt in blob for tgt in targets):
                        score += 3
            if score > best_score:
                best_score = score
                best_hint = doc["hint"]
        if best_score > 0 and best_hint:
            return best_hint

        # 4. Default to primary cited paper of the most recent turn
        return distinct_docs[0]["hint"]

    return ""


_MATH_UNIT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:\$\s*(?:\\ell|l)_?1\s*\$|\\ell_1\b|\bl1\s*(?:范数|正则|损失|最小化|norm|regularization|minimization)\b)", re.I),
        "l1 norm L1 regularization sparsity minimization compressed sensing",
    ),
    (
        re.compile(r"(?:\$\s*(?:\\ell|l)_?2\s*\$|\\ell_2\b|\bl2\s*(?:范数|正则|损失|norm|regularization|loss)\b)", re.I),
        "l2 norm L2 Euclidean loss least squares regularization",
    ),
    (
        re.compile(r"(?:\\mu\s*m\b|(?:\d+\s*)(?:μm|um)\b|微米)", re.I),
        "micrometer um μm spatial resolution lateral axial",
    ),
    (
        re.compile(r"(?:(?:\d+\s*)nm\b|纳米)", re.I),
        "nanometer nm wavelength lateral resolution super-resolution",
    ),
    (
        re.compile(r"(?:\\mu\s*s\b|微秒)", re.I),
        "microsecond us μs pattern period exposure integration time",
    ),
    (
        re.compile(r"(?:\\lambda\b|\$\s*\\lambda\s*\$)", re.I),
        "wavelength lambda optical spectral",
    ),
)


def expand_math_and_unit_equivalents(query: str) -> list[str]:
    """Return normalized BM25 search variants when explicit math norms or physical units appear."""
    q = str(query or "").strip()
    if not q:
        return []
    out: list[str] = []
    for pattern, expansion in _MATH_UNIT_RULES:
        if pattern.search(q):
            out.append(expansion)
    return out[:2]


def _scope_identity_keys(raw_path: object) -> set[str]:
    text = str(raw_path or "").strip().replace("\\", "/")
    if not text:
        return set()
    leaf = text.rstrip("/").rsplit("/", 1)[-1]
    stem = re.sub(r"(?:\.en)?\.md$", "", leaf, flags=re.IGNORECASE)
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    return {k.casefold() for k in (text, leaf, stem, f"{stem}.pdf", f"{stem}.en.md") if k}


def isolate_history_for_active_scope(
    hist: list[dict[str, Any]],
    *,
    active_scope_sources: list[str] | tuple[str, ...] | None,
    message_refs_by_user_id: dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Drop prior conversation turns grounded exclusively in out-of-scope papers when scope switches mid-chat."""
    items = [m for m in list(hist or []) if isinstance(m, dict)]
    if not items or not active_scope_sources:
        return items
    allowed_keys: set[str] = set()
    for src in active_scope_sources:
        allowed_keys.update(_scope_identity_keys(src))
    if not allowed_keys:
        return items

    refs_lookup: dict[int, dict[str, Any]] = {}
    for k, v in dict(message_refs_by_user_id or {}).items():
        try:
            uid = int(k)
        except (TypeError, ValueError):
            continue
        if uid > 0 and isinstance(v, dict):
            refs_lookup[uid] = v

    def _turn_is_out_of_scope(user_msg: dict[str, Any] | None, assistant_msg: dict[str, Any] | None) -> bool:
        turn_source_keys: set[str] = set()
        if isinstance(user_msg, dict):
            try:
                uid = int(user_msg.get("id") or 0)
            except (TypeError, ValueError):
                uid = 0
            rec = refs_lookup.get(uid)
            if isinstance(rec, dict):
                for hit in list(rec.get("hits") or []):
                    if not isinstance(hit, dict):
                        continue
                    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
                    turn_source_keys.update(_scope_identity_keys(meta.get("source_path") or hit.get("source_path")))
        if isinstance(assistant_msg, dict):
            meta = assistant_msg.get("meta") if isinstance(assistant_msg.get("meta"), dict) else {}
            for p in list(meta.get("canonical_hit_paths") or []):
                turn_source_keys.update(_scope_identity_keys(p))
        if not turn_source_keys:
            return False
        return len(turn_source_keys & allowed_keys) == 0

    filtered: list[dict[str, Any]] = []
    idx = 0
    while idx < len(items):
        cur = items[idx]
        role = str(cur.get("role") or "").strip().lower()
        if (
            role == "user"
            and idx + 1 < len(items)
            and str(items[idx + 1].get("role") or "").strip().lower() == "assistant"
        ):
            nxt = items[idx + 1]
            if not _turn_is_out_of_scope(cur, nxt):
                filtered.append(cur)
                filtered.append(nxt)
            idx += 2
            continue
        if role == "assistant" and _turn_is_out_of_scope(None, cur):
            idx += 1
            continue
        filtered.append(cur)
        idx += 1
    return filtered
