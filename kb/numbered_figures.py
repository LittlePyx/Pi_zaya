"""Look up a single printed figure using only the active index and selection."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from .equation_tags import requested_equation_tags
from .evidence_method_balance import distinctive_terms
from .evidence_questions import question_parts
from .evidence_tables import page_key
from .evidence_title import TITLE_FIELDS, split_title
from .excerpt_boundaries import SENTENCE_SPLIT, numbered_labels
from .numbered_evidence import requested_pages, selected_quotes


_TAG = r"(?:[A-Za-z]\.|[sS])?[1-9]\d{0,3}[a-zA-Z]?"
_REQUEST = re.compile(rf"(?<![A-Za-z])(?:fig(?:ure)?\.?|图)\s*({_TAG})(?![A-Za-z0-9]|\.\d)", re.I)
_OTHER = re.compile(
    r"[?？]\s*\S|\b(?:tables?|figs|figures|extended data|supplementary|supplemental|ignore|exclude|"
    r"except|without|panels?|instead of|rather than|not|never|skip)\b|(?:别用|忽略|不(?:要|用|含)|排除|子图|补充图|扩展图)|表\s*[sS]?\d",
    re.I,
)
_MORE = re.compile(
    r"\s*(?:[(（]\s*[a-zA-Z0-9]\s*[）)]|(?:[,、，&/–—-]|和|与|到|至|及|\b(?:to|and|or|versus|vs\.?)\b)"
    rf"\s*{_TAG}(?![A-Za-z0-9]))", re.I,
)
_IMAGE = re.compile(rf"!\[Figure(?: ({_TAG}))?\]\(\./assets/page_([1-9]\d*)_fig_[1-9]\d*\.png\)")
_CAPTION = re.compile(rf"(\*{{0,2}})Figure ({_TAG})[.:](\*{{0,2}})[ \t]+(.+)")
_LEGEND = re.compile(r"(?:[A-Z]{1,6} [A-Z]{1,6}|[A-Z]{1,8} \([a-zA-Z]{1,4}\)|\([a-z]\) [^.!?]{3,45})")
_MAX_SENTENCE = 640


def requested_figure(query: str) -> str:
    """A panel, supplement, appendix and main figure are not interchangeable."""
    if len(query) > 1600 or not re.search(r"fig|图", query, re.I):
        return ""
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    matches = list(_REQUEST.finditer(prompt))
    if (len(matches) != 1 or _MORE.match(prompt, matches[0].end()) or _OTHER.search(prompt)
            or split_title(prompt) or numbered_labels(prompt) or requested_equation_tags(prompt)
            or len(requested_pages(prompt)) > 1 or question_parts(prompt)):
        return ""
    return matches[0][1].casefold()


def _captions(text: str, page: str):
    """Bind only the adjacent image group and the caption line, never a following paragraph."""
    if "~~~" in text or "\x60\x60\x60" in text:
        return
    images = []
    gap = 0
    for line in text.splitlines():
        if image := _IMAGE.fullmatch(line):
            images.append(image)
            continue
        if not images or not line.strip():
            continue
        if gap < 3 and _LEGEND.fullmatch(line):
            gap += 1
            continue
        if (label := _CAPTION.fullmatch(line)) and all(i[2] == page for i in images):
            tag = label[2].casefold()
            numbers = [i[1].casefold() for i in images if i[1]]
            # Appendix images may have no integer alt text. Only accept a
            # literal appendix label immediately below a single such image.
            if numbers == [tag] or (not numbers and "." in tag and len(images) == 1 and not gap):
                yield tag, line
        images = []
        gap = 0


def _sentences(line: str) -> list[str]:
    label = _CAPTION.fullmatch(line)
    if not label or (label[1], label[3]) not in (("**", "**"), ("", ""), ("*", "")):
        return []
    if label[1] == "*" and not line.endswith("*"):
        return []
    sentences = [label[4]] if label[1] == "*" else SENTENCE_SPLIT.split(label[4])
    sentences[0] = line[:label.start(4)] + sentences[0]
    # A short title and its first explanatory sentence make one passage.
    if len(sentences) > 1 and len(sentences[0]) <= 48:
        end = line.index(sentences[1], len(sentences[0])) + len(sentences[1])
        if end <= _MAX_SENTENCE:
            sentences[:2] = [line[:end]]
    return list(dict.fromkeys(s for s in sentences if 12 <= len(s) <= _MAX_SENTENCE
                              and s.count("$") % 2 == 0 and "![" not in s
                              and not re.search(r"\[\s*\d+[\d, –-]*\]|\[Source passage\b", s, re.I)
                              and (s.endswith((".", "!", "?", "。", "！", "？", ".*")) or s == line)))


@dataclass(frozen=True)
class Caption:
    position: int
    source: str
    page: str
    line: str


def index_figures(chunks: list[dict]) -> dict[str, tuple[Caption, ...]]:
    by_tag = {}
    for pos, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        if "![Figure" not in text:
            continue
        meta = chunk.get("meta") or {}
        if (meta.get("structured_kind") or meta.get("citation_plan_evidence_quote")
                or meta.get("local_evidence_excerpt") or not (key := page_key(chunk))):
            continue
        for tag, line in _captions(text, key[1]):
            by_tag.setdefault(tag, {}).setdefault((*key, line), Caption(pos, *key, line))
    return {tag: tuple(rows.values()) for tag, rows in by_tag.items()}


def verified_caption(hit: dict, quote: str) -> bool:
    meta = hit.get("meta") or {}
    tag = meta.get("local_figure_tag")
    if not tag or not quote or quote != meta.get("citation_plan_evidence_quote") or not (key := page_key(hit)):
        return False
    return any(tag == name and quote in _sentences(line)
               for name, line in _captions(str(hit.get("text") or ""), key[1]))


_NAME = r"([A-Z][A-Za-z0-9-]{2,48}|\d{4}\.\d{4,5})"


def _owner(prompt: str) -> str:
    pos = _REQUEST.search(prompt)
    before = re.search(r"(?<![A-Za-z0-9-])" + _NAME + r"\s*(?:['’]s|的)\s*$", prompt[:pos.start()])
    after = re.match(r"\s+(?:of|from|in)\s+" + _NAME + r"(?![A-Za-z0-9-])", prompt[pos.end():])
    return (before or after)[1].casefold() if before or after else ""


def _named(source: str, meta: dict, name: str) -> bool:
    path = PurePosixPath(source).stem
    for field in (path, meta.get("source_name"), *(meta.get(k) for k in TITLE_FIELDS)):
        if name in re.findall(r"\d{4}\.\d{4,5}|[a-z0-9-]+", str(field or "").casefold()):
            return True
    return False


def _hit(row: Caption, chunk: dict, tag: str, quote: str) -> dict:
    meta = dict(chunk["meta"], local_figure_tag=tag, anchor_match_score=4.0, citation_plan_evidence_quote=quote)
    return dict(text=chunk["text"], meta=meta, score=0.0, id=chunk.get("id", str(row.position)))


def requested_captions(
    query: str, retriever, hits: list[dict], limit: int, *, source_paths: list[str], selection: list[dict] | None,
) -> list[dict] | None:
    tag = requested_figure(query)
    if not tag:
        return None
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    pages = requested_pages(prompt)
    owners = {}
    for row in retriever.numbered_figures.get(tag, ()):
        if not pages or row.page in pages:
            owners.setdefault(row.source, []).append(row)
    wanted = distinctive_terms(_REQUEST.sub("", prompt))
    rank = {}
    for i, hit in enumerate(hits):
        if key := page_key(hit):
            rank.setdefault(key[0], i)
    name = _owner(prompt)
    choices = []
    outside = False
    for source, rows in owners.items():
        if len(rows) != 1:
            continue
        row = rows[0]
        chunk = retriever._chunks[row.position]
        if page_key(chunk) != (source, row.page) or (name and not _named(source, chunk["meta"], name)):
            continue
        sentences = _sentences(row.line)
        if not sentences:
            continue
        # Score only eligible statements. Even a high-scoring sentence
        # next to a reader selection cannot vote on behalf of that source.
        if selection and source_paths:
            passages = [_hit(row, chunk, tag, s) for s in sentences]
            sentences = [h["meta"]["citation_plan_evidence_quote"]
                         for h in selected_quotes(passages, source_paths, selection)]
            if not sentences:
                outside = True
                continue
        strength = 0
        if wanted:
            scores = {s: len(wanted & distinctive_terms(s)) for s in sentences}
            sentences.sort(key=scores.__getitem__, reverse=True)
            strength = scores[sentences[0]]
        choices.append((strength, rank.get(source, len(hits)), row, sentences))
    if not choices:
        return [] if outside else None
    # Prefer subjects with multiple explicit matches to a number alone.
    # Round robin keeps equally numbered figures from different papers distinct.
    choices.sort(key=lambda item: (-item[0], item[1], item[2].source))
    minimum = 2 if choices[0][0] >= 2 else 0
    groups = [(row, sentences) for score, _, row, sentences in choices if score >= minimum]
    selected = []
    for i in range(limit):
        for row, sentences in groups:
            if i >= len(sentences):
                continue
            hit = _hit(row, retriever._chunks[row.position], tag, sentences[i])
            hit["meta"]["local_figure_sources"] = len(groups)
            selected.append(deepcopy(hit))
            if len(selected) == limit:
                return selected
    return selected
