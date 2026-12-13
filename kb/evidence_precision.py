"""Local, source-bound evidence selection and literal quote checks."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from kb.retrieval_source_scope import source_path_key
from kb.retriever_cache import get_cached_corpus_chunks
from kb.source_filters import is_temporary_source_path

_SUPPORTING = r"(?:supplementary|supplemental|supporting)"
_POINTER = re.compile(
    rf"\b(?:({_SUPPORTING})\s+)?(note|table|fig(?:ure)?)\.?\s*(?(1)S?|S)\s*(\d{{1,4}})\b", re.I,
)
_SUPP = re.compile(
    r"(?:^|[\s._-])(?:"
    r"(?:supp(?:lement(?:ary|al)?)?|supporting|si)(?:[\s._-]+(?:material[s]?|information|info|data))?"
    r"|moesm\d*(?:[\s._-]+esm)?|esm|sm|s0\d{1,2}"
    r")(?=$|[\s._-])",
    re.I,
)
_SUPP_TITLE_PREFIX = re.compile(
    r"^(?:supplementary|supplemental|supporting)\s+(?:information|materials?|data|notes?)\s*(?:for|:|[-–—]|to)?\s*",
    re.I,
)


@lru_cache(maxsize=2048)
def _family(path: str) -> tuple[str, bool]:
    stem = re.sub(r"(?i)(?:\.(?:en|zh))?\.md$|\.pdf$", "", re.split(r"[/\\]", path)[-1])
    name, count = _SUPP.subn("", stem)
    # Normalize Nature/Springer MOESM article code (e.g. 41377_2025_2021 <-> s41377-025-02021-7)
    nat = re.fullmatch(r"s?(\d{4,5})[-_](?:20|0)?(\d{2})[-_]0*(\d{2,5})(?:[-_]\d)?", name.strip(" _-."), re.I)
    if nat:
        return f"nat{nat[1]}{nat[2]}{nat[3]}", bool(count)
    return re.sub(r"[\W_]+", "", name.casefold()), bool(count)


def _metadata_family_overrides(db_dir: Path) -> dict[str, tuple[str, bool]]:
    """Use library.sqlite3 citation_meta (when present) to pair publisher-named SI files with their main paper."""
    lib_db = Path(db_dir).parent / "library.sqlite3"
    if not lib_db.is_file():
        return {}
    try:
        import json as _json
        import sqlite3
        from contextlib import closing

        overrides: dict[str, tuple[str, bool]] = {}
        with closing(sqlite3.connect(lib_db.as_uri() + "?mode=ro", uri=True, timeout=1.0)) as conn:
            rows = conn.execute("SELECT md_path, path, citation_meta_json FROM library_files").fetchall()
        for md_path, pdf_path, raw_meta in rows:
            meta = _json.loads(raw_meta) if raw_meta else {}
            if not isinstance(meta, dict):
                continue
            title = str(meta.get("title") or "").strip()
            if not title:
                continue
            stripped, n = _SUPP_TITLE_PREFIX.subn("", title)
            clean_title = re.sub(r"[\W_]+", "", (stripped if n else title).casefold())
            if len(clean_title) < 16:
                continue
            for p in (md_path, pdf_path):
                pk = source_path_key(str(p or ""))
                if pk:
                    _, stem_supp = _family(pk)
                    overrides[pk] = (f"title:{clean_title[:96]}", bool(n or stem_supp))
        return overrides
    except Exception:
        return {}


def _chunk_sort_key(item: tuple[str, dict]) -> tuple[int, int, str]:
    body, row = item
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    page = int(meta.get("page_start") or 999999)
    idx = int(meta.get("chunk_index") if isinstance(meta.get("chunk_index"), int) else meta.get("block_index") if isinstance(meta.get("block_index"), int) else 999999)
    return (page, idx, str(meta.get("chunk_id") or row.get("id") or body[:32]))


def _path(hit: dict) -> str:
    return str((hit.get("meta") or {}).get("source_path") or hit.get("source_path") or "")


def _supplement_label(kind: str, number: str) -> re.Pattern:
    # A figure or table without either the S or explicit supplementary qualifier
    # may point back to the main paper. Notes can be numbered within the SI.
    tag = r"fig(?:ure)?" if kind.startswith("fig") else kind
    label = rf"(?:{_SUPPORTING}\s+{tag}\.?\s*S?|{tag}\.?\s*S)"
    if kind == "note":
        label = rf"(?:{label}|note\.?)"
    return re.compile(rf"(?im)^[ \t#*>_]*{label}[ \t]*{number}\b(?!\.\d)")


def supplement_hits(
    hits: list[dict],
    db_dir: Path,
    allowed: list[str] | None = None,
    *,
    allow_scoped_companion: bool = False,
) -> list[dict]:
    """Add up to two independently citable SI captions or sections, never inline mentions."""
    if not hits or db_dir is None or allowed == []:
        return hits
    scope = {source_path_key(path) for path in allowed} if allowed is not None else None
    meta_families = _metadata_family_overrides(Path(db_dir))

    def resolve_family(path_key: str) -> tuple[str, bool]:
        fam, is_supp = _family(path_key)
        if path_key in meta_families:
            m_fam, m_supp = meta_families[path_key]
            return (fam or m_fam), (is_supp or m_supp), m_fam
        return fam, is_supp, ""

    pointers: dict[tuple[str, str, str], str] = {}
    alt_family_to_primary: dict[str, str] = {}
    mains: dict[str, set[str]] = {}
    for hit in hits:
        if (hit.get("meta") or {}).get("evidence_ready") is False:
            continue
        path = source_path_key(_path(hit))
        family, is_supp, alt_fam = resolve_family(path)
        if is_supp or not family or (scope is not None and path not in scope):
            continue
        mains.setdefault(family, set()).add(path)
        if alt_fam:
            alt_family_to_primary[alt_fam] = family
        for match in _POINTER.finditer(str(hit.get("text") or "")):
            if len(pointers) >= 8:
                break
            kind = match[2].lower()
            pointers.setdefault((family, "fig" if kind.startswith("fig") else kind, match[3]), path)
    if not pointers:
        return hits
    families = {key[0] for key in pointers}
    if scope is not None and not allow_scoped_companion:
        scope_fams = set()
        for sp in scope:
            sf, s_supp, s_alt = resolve_family(sp)
            if s_supp:
                scope_fams.add(sf)
                if s_alt and s_alt in alt_family_to_primary:
                    scope_fams.add(alt_family_to_primary[s_alt])
        if families.isdisjoint(scope_fams):
            return hits
    try:
        chunks = get_cached_corpus_chunks(Path(db_dir))
    except (OSError, ValueError):
        return hits
    companions: dict[str, list[tuple[str, dict]]] = {}
    for row in chunks:
        path = source_path_key(_path(row))
        raw_fam, is_supp, alt_fam = resolve_family(path)
        family = raw_fam if raw_fam in families else alt_family_to_primary.get(alt_fam, raw_fam)
        if family not in families:
            continue
        if scope is not None and path not in scope and not (allow_scoped_companion and is_supp):
            continue
        if is_supp:
            # The cache includes quarantined chunks that BM25 normally skips.
            if (row.get("meta") or {}).get("evidence_ready") is False or is_temporary_source_path(_path(row)):
                continue
            companions.setdefault(family, []).append((path, row))
        else:
            mains[family].add(path)
    out = list(hits)
    seen = {(source_path_key(_path(h)), str(h.get("text") or "")) for h in hits}
    for (family, kind, number), main in pointers.items():
        if mains[family] != {main}:
            continue
        pattern = _supplement_label(kind, number)
        candidates: dict[str, dict[str, dict]] = {}
        for path, row in companions.get(family, []):
            meta = row.get("meta") or {}
            body = str(row.get("text") or "")
            heading = str(meta.get("heading_path") or "").rsplit(" / ", 1)[-1]
            if body.strip() and (pattern.search(body) or pattern.search(heading)):
                candidates.setdefault(path, {})[body] = row
        if len(candidates) != 1:
            continue
        path, passages = next(iter(candidates.items()))
        # A shared section heading can span several chunks. Prefer a single
        # explicit caption; abstain if competing explicit captions exist, but
        # allow multi-chunk supplementary notes sharing one section heading.
        if len(passages) > 1:
            explicit_body = {body: row for body, row in passages.items() if pattern.search(body)}
            if len(explicit_body) > 1:
                continue
            if len(explicit_body) == 1:
                passages = explicit_body
            elif kind == "note":
                headings = {str((r.get("meta") or {}).get("heading_path") or "").rsplit(" / ", 1)[-1].casefold() for r in passages.values()}
                if len(headings) == 1:
                    lead_body, lead_row = min(passages.items(), key=_chunk_sort_key)
                    passages = {lead_body: lead_row}
        if len(passages) != 1:
            continue
        body, row = next(iter(passages.items()))
        if (path, body) in seen:
            continue
        out.append({**row, "meta": {**(row.get("meta") or {}), "supplementary_link": True}})
        seen.add((path, body))
        if len(out) >= len(hits) + 2:
            break
    return out


def cited_passage(hit: dict) -> str:
    """A selected quotation takes precedence over a nearby retrieval window."""
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    quote = str(meta.get("citation_plan_evidence_quote") or meta.get("local_evidence_excerpt") or "").strip()
    if quote:
        return quote
    parts = [str(hit.get("text") or ""), str(meta.get("parent_context_passage") or "")]
    for key in ("ref_show_snippets", "ref_snippets", "source_passages"):
        values = meta.get(key) or hit.get(key) or []
        if isinstance(values, str):
            parts.append(values)
        elif isinstance(values, (list, tuple)):
            parts.extend(v for v in values if isinstance(v, str))
    return "\n\n".join(dict.fromkeys(p.strip() for p in parts if p.strip()))


def claim_granularity(claim: str, hits: list[dict], matches: list[dict]) -> str:
    value = re.sub(r"\[\d+(?:\s*[,，-]\s*\d+)*\]", "", claim).strip(" \n\t“”\".。")
    value = " ".join(value.split())
    indices = {idx for item in matches if isinstance(idx := item.get("citation_index"), int) and 1 <= idx <= len(hits)}
    if 8 <= len(value) < 280:
        for i in indices:
            for paragraph in re.split(r"\n\s*\n", cited_passage(hits[i - 1])):
                if re.search(r"(?<![A-Za-z0-9_.-])" + re.escape(value) + r"(?![A-Za-z0-9_-]|\.\d)", " ".join(paragraph.split())):
                    return "verbatim"
    passages = {(source_path_key(_path(hits[i - 1])), " ".join(cited_passage(hits[i - 1]).split())) for i in indices}
    return "synthesis" if len(passages) > 1 else "paraphrase"


def annotate_claims(rows: list[dict], hits: list[dict]) -> None:
    """Enrich the completed trace without changing the frozen verifier contract."""
    for row in rows:
        if row.get("supported") and row.get("matched_sources"):
            row["granularity"] = claim_granularity(row["text"], hits, row["matched_sources"])


_VERB_FORMS = {
    form: base
    for base in ("require", "use", "support", "include", "improve", "increase", "decrease", "reduce",
                 "raise", "need", "provide", "contain", "detect", "perform", "report", "retain", "store")
    for form in (base + "s", base + ("d" if base.endswith("e") else "ed"))
}
_INFLECTED = re.compile(r"\b(?:" + "|".join(_VERB_FORMS) + r")\b")
_DIRECTION = re.compile(r"\b(?:increase|raise|reduce|decrease|higher|lower|faster|slower|with|without)\b|提高|增加|降低|减少")
_OPPOSITES = (
    ({"increase", "raise"}, {"decrease", "reduce"}),
    ({"higher"}, {"lower"}), ({"faster"}, {"slower"}), ({"with"}, {"without"}),
    ({"提高", "增加"}, {"降低", "减少"}),
)
_UNCERTAIN = re.compile(r"\b(?:may|might|could|would|can|if|unless|only|no|nor|never|neither|sometimes|possibly)\b|可能|如果|仅|并非|无法")


def _opposite_direction(key: str, other: str) -> bool:
    # An opposite is decisive only when it is the single difference between
    # otherwise identical assertions. Keep every subject, number and condition.
    first, second = list(_DIRECTION.finditer(key)), list(_DIRECTION.finditer(other))
    if len(first) != 1 or len(second) != 1 or _UNCERTAIN.search(key) or _UNCERTAIN.search(other):
        return False
    a, b = first[0], second[0]
    if key[:a.start()] != other[:b.start()] or key[a.end():] != other[b.end():]:
        return False
    return any((a[0] in up and b[0] in down) or (a[0] in down and b[0] in up) for up, down in _OPPOSITES)


def _proposition(text: str) -> tuple[str, bool]:
    text = re.sub(r"^(?:(?:why|how come|since|given that)\s+|为什么|为何|既然|请问)", "", text.strip(), flags=re.I)
    text = re.sub(r"^(?:does|do|did)\s+", "", text, flags=re.I)
    text = re.sub(r"^(is|are|was|were)\s+((?:the\s+)?[\w-]+)\s+", r"\2 \1 ", text, flags=re.I)
    text = re.sub(r"[?.!。？！]+$", "", text.strip()).casefold()
    # Compare entire propositions, preserving conditions, numbers and qualifiers.
    text = _INFLECTED.sub(lambda m: _VERB_FORMS[m[0]], text)
    text = re.sub(r"\b(require|need) no (?!more\b|less\b|fewer\b)", r"not \1 ", text)
    text = re.sub(r"\b(require|need) (?:a|an) ", r"\1 ", text)
    text = re.sub(r"\bnever (?=(?:require|need|use|include|support|detect|report|perform)\b)", "not ", text)
    neg = r"\b(?:(?:does|do|did)\s+)?not\b|(?:并不|不|没有|未)(?=需要|依赖|使用|采用|支持|能够|可以|提高|提升|包含|增加|降低|导致|影响|存在)"
    text, n = re.subn(neg, "", text)
    key = " ".join(text.split())
    return (key if n <= 1 else ""), bool(n)


def opposite_proposition(claim: str, evidence: str) -> bool:
    """Recognize a polarity reversal without removing qualifiers or conditions."""
    key, negative = _proposition(claim)
    minimum = 6 if re.search(r"[\u4e00-\u9fff]", key) else 8
    if len(key) < minimum or _UNCERTAIN.search(key):
        return False
    for sentence in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", evidence):
        if sentence.strip().endswith(("?", "？")):
            continue
        other, negated = _proposition(sentence)
        if key == other and negated != negative and not re.search(r"\bwithout\b", key):
            return True
        if not negative and not negated and _opposite_direction(key, other):
            return True
    return False


def counterexample(prompt: str, hits: list[dict], allowed: set[int] | None = None, *, db_dir: Path | str | None = None) -> str:
    """Refute unambiguous polarity flips of the same full proposition (including cross-lingual loaded premises)."""
    from kb.claim_polarity_guard import claim_polarity_conflicts, explicit_operation_conflict, extract_presupposed_claim

    if not re.match(r"^(?:why\b|how come\b|since\b|given that\b|为什么|为何|既然|难道不是)", prompt.strip(), re.I):
        return ""
    key, negative = _proposition(prompt)
    if len(key) < 6 or re.search(r"\b(?:only|unless|never|without|no|nor)\b|仅|并非|无法", key):
        return ""
    prompt_has_cjk = bool(re.search(r"[\u4e00-\u9fff]", prompt))
    premise_stmt = extract_presupposed_claim(prompt)
    evidence = ""
    for index, hit in enumerate(hits, 1):
        if allowed is not None and index not in allowed:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", str(hit.get("text") or "")):
            sentence = sentence.strip()
            if not sentence or len(sentence) > 300 or re.search(r"[\[\]<>|#?？]|^(?:why|since|given|how come|为什么|既然|为何)", sentence, re.I):
                continue
            sent_has_cjk = bool(re.search(r"[\u4e00-\u9fff]", sentence))
            if prompt_has_cjk == sent_has_cjk:
                if len(key) < 8 and not prompt_has_cjk:
                    continue
                source_key, source_negative = _proposition(sentence)
                if source_key != key:
                    continue
                if negative == source_negative:
                    return ""
                if not evidence:
                    evidence = (f"原文与问题前提相反，“{sentence}” [{index}]。" if prompt_has_cjk
                                else f'The source contradicts the premise with “{sentence}” [{index}].')
            elif premise_stmt and not re.search(r"\b(?:under|when|if|unless|only|during|except)\b|在.{1,16}下|如果|仅在", sentence, re.I):
                if claim_polarity_conflicts(premise_stmt, sentence, db_dir=db_dir) or explicit_operation_conflict(premise_stmt, sentence, db_dir=db_dir):
                    if not evidence:
                        evidence = (f"原文与问题前提相反，“{sentence}” [{index}]。" if prompt_has_cjk
                                    else f'The source contradicts the premise with “{sentence}” [{index}].')
    return evidence
