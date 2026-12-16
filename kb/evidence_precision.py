"""Local, source-bound evidence selection and literal quote checks."""
from __future__ import annotations

import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from kb.retrieval_source_scope import basket_source, selected_anchor_matches, source_path_key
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


@dataclass(frozen=True)
class _Document:
    family: str
    supplement: bool
    title: str = ""
    doi: str = ""

    def matches(self, other: _Document) -> bool:
        if self.doi and other.doi:
            return self.doi == other.doi
        if self.title and other.title:
            return self.title == other.title
        return bool(self.family) and self.family == other.family


def _document_identities(paths: set[str], library: Path) -> dict[str, _Document]:
    """Map a PDF to its converted Markdown only when the stem is unique on both sides."""
    docs = {path: _Document(*_family(path)) for path in paths}
    if not library.is_file():
        return docs
    from kb.library_store import LibraryStore

    by_stem: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        stem = re.sub(r"(?:\.(?:en|zh))?\.md$|\.pdf$", "", path.rsplit("/", 1)[-1])
        by_stem[stem].append(path)
    try:
        records = LibraryStore.citation_identities(library, set(by_stem))
    except (sqlite3.Error, OSError, ValueError):
        return docs
    titles: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for stem, title, doi in records:
        titles[stem].append((title, doi))
    for stem, values in titles.items():
        if len(values) != 1 or len(by_stem[stem]) != 1:
            continue
        path = by_stem[stem][0]
        title, doi = values[0]
        stripped, prefix = _SUPP_TITLE_PREFIX.subn("", title.strip())
        clean = re.sub(r"[\W_]+", "", stripped.casefold())
        doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", doi.strip().casefold())
        if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
            doi = ""
        doc = docs[path]
        docs[path] = _Document(doc.family, bool(prefix or doc.supplement), clean if len(clean) >= 16 else "", doi)
    return docs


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
    selection: list[dict] | None = None,
    library_db_path: Path | str | None = None,
) -> list[dict]:
    """Add at most two SI excerpts. A selected source never implicitly selects its siblings."""
    if not hits or db_dir is None:
        return hits
    scope = {source_path_key(path) for path in allowed if path} if allowed is not None else None
    items: dict[str, list[dict]] = defaultdict(list)
    if selection is not None:
        for item in selection:
            if key := source_path_key(basket_source(item)):
                items[key].append(item)
        scope = set(items) if scope is None else scope & set(items)
        allow_scoped_companion = False
    if scope is not None and len(scope) < (1 if allow_scoped_companion else 2):
        return hits
    pointers: dict[tuple[str, str, str], None] = {}
    for hit in hits:
        path = source_path_key(_path(hit))
        if not path or (scope is not None and path not in scope) or is_temporary_source_path(path):
            continue
        if (hit.get("meta") or {}).get("evidence_ready") is False:
            continue
        for match in _POINTER.finditer(str(hit.get("text") or "")):
            kind = match[2].lower()
            pointers[(path, "fig" if kind.startswith("fig") else kind, match[3])] = None
            if len(pointers) >= 8:
                break
        if len(pointers) >= 8:
            break
    if not pointers:
        return hits
    try:
        chunks = get_cached_corpus_chunks(Path(db_dir))
    except (OSError, ValueError):
        return hits
    # Resolve ambiguity *before* automatic pairing. Explicitly selecting both
    # papers disambiguates the source paths, but never bypasses anchor checks.
    by_path: dict[str, list[dict]] = defaultdict(list)
    for row in chunks:
        path = source_path_key(_path(row))
        if scope is not None and path not in scope and not allow_scoped_companion:
            continue
        if not path or (row.get("meta") or {}).get("evidence_ready") is False:
            continue
        if selection is not None and not any(selected_anchor_matches(row, item) is not False for item in items[path]):
            continue
        by_path[path].append(row)
    paths = {path for path in by_path if not is_temporary_source_path(path)}
    paths.update(main for main, _, _ in pointers)
    library = Path(library_db_path or os.environ.get("KB_LIBRARY_DB") or Path(db_dir).parent / "library.sqlite3")
    docs = _document_identities(paths, library.expanduser())
    owners: dict[str, set[str]] = defaultdict(set)
    for path, doc in docs.items():
        if not doc.supplement:
            for key in (doc.family, doc.title, doc.doi):
                if key:
                    owners[key].add(path)
    companions: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for path, doc in docs.items():
        if not doc.supplement:
            continue
        candidates = owners.get(doc.family, set()) | owners.get(doc.title, set()) | owners.get(doc.doi, set())
        matches = [p for p in candidates if doc.matches(docs[p])]
        if len(matches) != 1:
            continue
        main = matches[0]
        if scope is not None and path not in scope and Path(path).parent != Path(main).parent:
            continue
        companions[main].extend((path, row) for row in by_path.get(path, ()))
    out = list(hits)
    seen = {(source_path_key(_path(h)), str(h.get("text") or "")) for h in hits}
    for main, kind, number in pointers:
        pattern = _supplement_label(kind, number)
        candidates: dict[str, dict[str, dict]] = {}
        for path, row in companions.get(main, []):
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
    if "printed_equation_tag" in meta or meta.get("local_equation_image"):
        return ""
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


_CLAIM_START = re.compile(r"(?<![A-Za-z0-9_.-])")
_CLAIM_END = re.compile(r"(?![A-Za-z0-9_-]|\.\d)")


def _verbatim_in(value: str, paragraph: str) -> bool:
    """Check every exact occurrence without compiling the claim into a regex."""
    start = paragraph.find(value)
    while start >= 0:
        if _CLAIM_START.match(paragraph, start) and _CLAIM_END.match(paragraph, start + len(value)):
            return True
        start = paragraph.find(value, start + 1)
    return False


def claim_granularity(claim: str, hits: list[dict], matches: list[dict]) -> str:
    value = re.sub(r"\[\d+(?:\s*[,，-]\s*\d+)*\]", "", claim).strip(" \n\t“”\".。")
    value = " ".join(value.split())
    indices = {idx for item in matches if isinstance(idx := item.get("citation_index"), int) and 1 <= idx <= len(hits)}
    if 8 <= len(value) < 280:
        for i in indices:
            for paragraph in re.split(r"\n\s*\n", cited_passage(hits[i - 1])):
                if _verbatim_in(value, " ".join(paragraph.split())):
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


def premise_contradiction(
    prompt: str, hits: list[dict], allowed: set[int] | None = None, *, db_dir: Path | str | None = None,
) -> tuple[int, str] | None:
    """Abstain if another admissible sentence supports the same premise."""
    from kb.claim_polarity_guard import extract_presupposed_claim, premise_stance
    from kb.retrieval_terms import active_terms_dir

    premise = extract_presupposed_claim(prompt)
    if not premise:
        return None
    key, negative = _proposition(prompt)
    if len(key) < 6 or _UNCERTAIN.search(key) or re.search(r"\bwithout\b", key):
        return None
    zh = bool(re.search(r"[\u4e00-\u9fff]", prompt))
    root = active_terms_dir(db_dir)
    result = None
    for index, hit in enumerate(hits, 1):
        if not isinstance(hit, dict) or (allowed is not None and index not in allowed):
            continue
        meta = hit.get("meta") or {}
        if meta.get("evidence_ready") is False:
            continue
        body = meta.get("citation_plan_evidence_quote") or meta.get("local_evidence_excerpt") or hit.get("text") or ""
        for raw in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", str(body)):
            sentence = raw.strip()
            if not sentence or len(sentence) > 300 or re.search(r"[\[\]<>|#?？]|^(?:why|since|given|how come|为什么|既然|为何)", sentence, re.I):
                continue
            same_language = zh == bool(re.search(r"[\u4e00-\u9fff]", sentence))
            other, negated = _proposition(sentence)
            if same_language and other == key and (zh or len(key) >= 8):
                stance = negative == negated
            else:
                stance = premise_stance(premise, sentence, db_dir=root)
            if stance is True:
                return None
            if stance is False and result is None:
                result = (index, sentence)
    return result


def counterexample(prompt: str, hits: list[dict], allowed: set[int] | None = None, *, db_dir: Path | str | None = None) -> str:
    conflict = premise_contradiction(prompt, hits, allowed, db_dir=db_dir)
    if not conflict:
        return ""
    index, sentence = conflict
    if re.search(r"[\u4e00-\u9fff]", prompt):
        return f"原文与问题前提相反，“{sentence}” [{index}]。"
    return f'The source contradicts the premise with “{sentence}” [{index}].'
