"""Local, source-bound evidence selection and literal quote checks."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from kb.retriever_cache import get_cached_corpus_chunks

_POINTER = re.compile(r"\b(?:(?:supplementary|supplemental|supporting)\s+(note|table|fig(?:ure)?)\.?\s*S?(\d+)|(?:fig(?:ure)?|table)\.?\s*S(\d+))\b", re.I)
_SUPP = re.compile(r"(?:^|[\s._-])(?:supp(?:lement(?:ary|al)?)?|supporting|si)(?:[\s._-]+(?:material[s]?|information|info|data))?(?=$|[\s._-])", re.I)


@lru_cache(maxsize=2048)
def _family(path: str) -> tuple[str, bool]:
    stem = re.sub(r"(?i)(?:\.(?:en|zh))?\.md$|\.pdf$", "", re.split(r"[/\\]", path)[-1])
    name, count = _SUPP.subn("", stem)
    return re.sub(r"[\W_]+", "", name.casefold()), bool(count)


def _path(hit: dict) -> str:
    return str((hit.get("meta") or {}).get("source_path") or hit.get("source_path") or "")


def supplement_hits(hits: list[dict], db_dir: Path, allowed: list[str] | None = None) -> list[dict]:
    """Add at most two distinct, independently citable companions within scope."""
    if not hits or db_dir is None or allowed == []:
        return hits
    pointers = []
    for hit in hits:
        for match in _POINTER.finditer(str(hit.get("text") or "")):
            family, is_supp = _family(_path(hit))
            if is_supp or not family:
                continue
            kind = (match[1] or match[0]).lower()
            label = r"fig(?:ure)?" if kind.startswith("fig") else "table" if kind.startswith("table") else "note"
            number = match[2] or match[3]
            pointers.append((family, re.compile(rf"\b{label}\.?\s*S?{number}\b", re.I)))
    if not pointers:
        return hits
    allowed_paths = {str(Path(p).resolve()) for p in allowed or []}
    try:
        chunks = get_cached_corpus_chunks(Path(db_dir))
    except (OSError, ValueError):
        return hits
    out = list(hits)
    seen = {(_path(h), str(h.get("text") or "")) for h in hits}
    for family, pattern in pointers[:8]:
        matches = {}
        for row in chunks:
            path = _path(row)
            if _family(path) != (family, True) or (allowed is not None and str(Path(path).resolve()) not in allowed_paths):
                continue
            meta = row.get("meta") or {}
            body = str(row.get("text") or "")
            if body and pattern.search(str(meta.get("heading_path") or "") + "\n" + body):
                matches.setdefault(path, row)
        if len(matches) == 1:
            path, row = next(iter(matches.items()))
            identity = (path, str(row["text"]))
            if identity not in seen:
                out.append({**row, "meta": {**row["meta"], "supplementary_link": True}})
                seen.add(identity)
                if len(out) >= len(hits) + 2:
                    break
    return out


def claim_granularity(claim: str, hits: list[dict], matches: list[dict]) -> str:
    value = re.sub(r"\[\d+(?:\s*[,，-]\s*\d+)*\]", "", claim).strip(" \n\t“”\".。")
    value = " ".join(value.split())
    indices = {idx for item in matches if isinstance(idx := item.get("citation_index"), int) and 1 <= idx <= len(hits)}
    if 8 <= len(value) < 280:
        for i in indices:
            for paragraph in re.split(r"\n\s*\n", str(hits[i - 1].get("text") or "")):
                if re.search(r"(?<![\d.])" + re.escape(value) + r"(?!\d)", " ".join(paragraph.split())):
                    return "verbatim"
    passages = {(_path(hits[i - 1]), str(hits[i - 1].get("text") or "")) for i in indices}
    return "synthesis" if len(passages) > 1 else "paraphrase"


def annotate_claims(rows: list[dict], hits: list[dict]) -> None:
    """Enrich the completed trace without changing the frozen verifier contract."""
    for row in rows:
        if row.get("supported") and row.get("matched_sources"):
            row["granularity"] = claim_granularity(row["text"], hits, row["matched_sources"])


def _proposition(text: str) -> tuple[str, bool]:
    text = re.sub(r"^(?:(?:why|how come|since|given that)\s+|为什么|为何|既然|请问)", "", text.strip(), flags=re.I)
    text = re.sub(r"^(?:does|do|did)\s+", "", text, flags=re.I)
    text = re.sub(r"^(is|are|was|were)\s+((?:the\s+)?[\w-]+)\s+", r"\2 \1 ", text, flags=re.I)
    text = re.sub(r"[?.!。？！]+$", "", text.strip()).casefold()
    # Compare entire propositions, preserving conditions, numbers and qualifiers.
    neg = r"\b(?:(?:does|do|did)\s+)?not\b|(?:并不|不|没有|未)(?=需要|依赖|使用|采用|支持|能够|可以|提高|提升|包含|增加|降低|导致|影响|存在)"
    text, n = re.subn(neg, "", text)
    text = re.sub(r"\b(require|use|support|improve|increase|reduce|need)s\b", r"\1", text)
    key = " ".join(text.split())
    return (key if n <= 1 else ""), bool(n)


def counterexample(prompt: str, hits: list[dict], allowed: set[int] | None = None) -> str:
    """Refute only unambiguous polarity flips of the same full proposition."""
    if not re.match(r"^(?:why\b|how come\b|since\b|given that\b|为什么|为何|既然)", prompt.strip(), re.I):
        return ""
    key, negative = _proposition(prompt)
    if len(key) < 8 or re.search(r"\b(?:only|unless|never|without|no|nor)\b|仅|并非|无法", key):
        return ""
    evidence = ""
    for index, hit in enumerate(hits, 1):
        if allowed is not None and index not in allowed:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", str(hit.get("text") or "")):
            sentence = sentence.strip()
            if not sentence or len(sentence) > 300 or re.search(r"[\[\]<>|#?？]|^(?:why|since|given|how come|为什么|既然|为何)", sentence, re.I):
                continue
            source_key, source_negative = _proposition(sentence)
            if source_key != key:
                continue
            if negative == source_negative:
                return ""
            if not evidence:
                evidence = (f"原文与问题前提相反，“{sentence}” [{index}]。" if re.search(r"[\u4e00-\u9fff]", prompt)
                            else f'The source contradicts the premise with “{sentence}” [{index}].')
    return evidence
