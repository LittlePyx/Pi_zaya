from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import (
    Any,
    Mapping,
)
from kb.evidence_text import looks_bibliography_entry_context


_ORIGIN_INTENT_RE = re.compile(
    r"(?i)(怎么来|从哪(?:里)?来|来源|出处|源头|借鉴|上游|前人|已有|先前|之前|早期|"
    r"谁提出|谁发明|谁最早|原创|不是.*原创|origin|source|upstream|prior|previous|"
    r"borrowed|based on|inspired|who proposed|who introduced|come from|came from)"
)
_STRONG_ORIGIN_INTENT_RE = re.compile(
    r"(?i)(怎么来|从哪(?:里)?来|出处|源头|借鉴|上游|前人|谁提出|谁发明|谁最早|原创|不是.*原创|"
    r"origin|upstream|borrowed|based on|inspired|who proposed|who introduced|come from|came from)"
)
_LINEAGE_INTENT_RE = re.compile(
    r"(?i)(?:\blineage\b|"
    r"\b(?:research|method|technical|development)\s+"
    r"(?:trajectory|history|lineage|evolution)\b|"
    r"\b(?:evolution(?:ary)?|historical|developmental)\s+"
    r"(?:trajectory|history|lineage)\b|"
    r"\bhistory\s+of\b|"
    r"\b(?:evolution|evolv(?:e|ed|ing))\s+from\b.{1,80}\bto\b|"
    r"\bfrom\b.{1,80}\bto\b.{0,40}\b(?:evolution|lineage|history|trajectory)\b|"
    r"(?:脉络|沿革|演进|发展主线|演化(?:脉络|历史|轨迹|路线))|"
    r"(?:怎么|如何).{0,20}从.{1,40}(?:走到|发展到|演进到|演化到)|"
    r"(?:从|由).{1,50}(?:到|至|走到|发展到|演进到|演化到|转向).{0,30}"
    r"(?:发展路线|发展主线|脉络|沿革|演进|演化))"
)
_SOURCE_MARKER_REQUEST_RE = re.compile(
    r"(?i)(?:来源|引用|证据)(?:编号|序号|标号)|(?:编号|序号|标号).{0,8}(?:来源|引用|证据)|"
    r"(?:标出|标注|给出|注明|附上).{0,24}(?:来源|引用|证据|依据)|"
    r"(?:每个|各个|逐(?:条|项|句)|结论).{0,24}(?:来源|引用|证据|依据)|"
    r"(?:可点击|点回|回原文).{0,20}(?:来源|引用|证据|依据)|"
    r"source\s+(?:number|marker|citation)|citation\s+(?:number|marker)|"
    r"(?:each|every).{0,16}(?:claim|conclusion|sentence).{0,24}(?:source|citation|evidence)"
)
_COMPARE_INTENT_RE = re.compile(
    r"(?i)(对比|比较|区别|差异|哪个更|优缺点|"
    r"(?:分别|各自).{0,30}(?:什么|哪些|如何|怎样|决定|并行|作用|机制)|"
    r"同一(?:层面|类型|维度)|(?:搭配|一起)(?:读|阅读)|"
    r"trade-?off|versus|vs\.?|compare|comparison|difference|respectively|"
    r"\bboth\b.{0,160}\beach(?:\s+method)?\b|"
    r"(?:benefits?|advantages?|improvements?).{0,120}(?:risks?|limitations?|drawbacks?|challenges?)|"
    r"(?:risks?|limitations?|drawbacks?|challenges?).{0,120}(?:benefits?|advantages?|improvements?))"
)
_METHOD_INTENT_RE = re.compile(
    r"(?i)(怎么做|如何做|如何实现|流程|步骤|训练|公式|算法|方法|(?:技术|研究|方法)路线|"
    r"method|implementation|pipeline|train|derive)"
)
_BEGINNER_INTENT_RE = re.compile(
    r"(?i)(看不懂|入门|初学|小白|通俗|简单讲|overview|explain|intuitive|beginner|plain language)"
)
_SCOPE_BOUNDARY_INTENT_RE = re.compile(
    r"(?i)(主线.{0,8}关系|关系大吗|相关大吗|值得.{0,8}读|relevant|relevance|worth reading|research line)"
)
_MULTI_SLOT_COVERAGE_RE = re.compile(
    r"(?i)(?:哪几篇|每篇|逐篇|分别|各自|逐一|"
    r"which\s+papers?|each\s+paper|per\s+paper|each\s+method|respectively)"
)
_PER_PAPER_COVERAGE_RE = re.compile(
    r"(?i)(?:每篇(?:论文|文章|文献)?|逐篇|each\s+paper|per\s+paper)"
)
_REVIEW_CONTEXT_RE = re.compile(r"(?i)\b(?:review|survey)\b|\u7efc\u8ff0")
_BIBLIOGRAPHY_HEADING_RE = re.compile(
    r"(?i)(?:^|\s/\s)(?:references?|bibliography|works\s+cited|\u53c2\u8003\u6587\u732e)\s*$"
)
_AUTHOR_BIOGRAPHY_ALIAS_RE = re.compile(
    r"(?i)(?:\bauthor(?:s)?\s+biograph(?:y|ies)\b|\bauthor\s+profiles?\b|"
    r"\u4f5c\u8005(?:\u7b80\u4ecb|\u4ecb\u7ecd|\u5c65\u5386|\u4fe1\u606f))"
)
_INLINE_REFERENCE_MARKER_RE = re.compile(r"(?<!\[)\[([^\[\]]{1,80})\](?!\])")
_FOVEATED_DYNAMIC_SUPERSAMPLING_INTENT_RE = re.compile(
    r"(?i)\bfoveat(?:ed|ion|al)?\b|\bdynamic[-\s]+supersampl(?:e|ing)\b|"
    r"动态\s*超采样|中心凹|注视点|"
    r"(?:只|仅).{0,10}(?:盯|关注).{0,16}(?:重要|重点|感兴趣)(?:区域|地方)?"
    r".{0,12}(?:多拍|多采样|增加采样)|"
    r"(?:重要|重点|感兴趣)(?:区域|地方).{0,10}(?:多拍|多采样|增加采样)"
)
_FOVEATED_DYNAMIC_SUPERSAMPLING_SOURCE_RE = re.compile(
    r"(?i)(?:sciadv[-_\s]*2017[-_\s]*)?adaptive[-_\s]+foveated[-_\s]+"
    r"single[-_\s]*pixel[-_\s]+imaging[-_\s]+with[-_\s]+dynamic[-_\s]+supersampling"
)


def _compact_text(value: Any, *, max_len: int = 240) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_len:
        return text
    return text[: max(0, max_len - 1)].rstrip() + "..."


def _is_author_biography_surface(value: Any) -> bool:
    return bool(_AUTHOR_BIOGRAPHY_ALIAS_RE.search(str(value or "")))


def _first_text(raw: Mapping[str, Any], *keys: str, max_len: int = 240) -> str:
    for key in keys:
        text = _compact_text(raw.get(key), max_len=max_len)
        if text:
            return text
    return ""


def _source_name(source_path: str) -> str:
    text = str(source_path or "").strip()
    if not text:
        return ""
    name = Path(text).name or text
    for suffix in (".en.md", ".md"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _positive_ints(values: Any, *, limit: int = 6) -> list[int]:
    out: list[int] = []
    for raw in list(values or []):
        try:
            n = int(raw)
        except Exception:
            continue
        if n <= 0 or n in out:
            continue
        out.append(n)
        if len(out) >= max(1, int(limit)):
            break
    return out


def _nonnegative_int(value: Any, *, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return max(0, int(default))


def _source_file_signature(source_path: str) -> tuple[str, int, int] | None:
    path = Path(str(source_path or "")).expanduser()
    if not path.is_file():
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return str(path), int(stat.st_mtime_ns), int(stat.st_size)


@lru_cache(maxsize=64)
def _source_text_for_signature(path_text: str, _mtime_ns: int, _size: int) -> str:
    try:
        return Path(path_text).read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError):
        return ""


@lru_cache(maxsize=64)
def _source_sentences_for_signature(
    path_text: str,
    mtime_ns: int,
    size: int,
) -> tuple[str, ...]:
    raw = _source_text_for_signature(path_text, mtime_ns, size)
    return tuple(
        re.sub(r"\s+", " ", sentence).strip()
        for sentence in re.split(r"(?<=[.!?])\s+", raw)
        if str(sentence or "").strip()
    )


def _source_sentences(source_path: str) -> list[str]:
    signature = _source_file_signature(source_path)
    if signature is None:
        return []
    return list(_source_sentences_for_signature(*signature))


def _split_source_sentences(text: str) -> list[str]:
    """Split prose without treating a scientific figure abbreviation as a stop."""

    figure_stop = "Fig\ue000"
    protected = re.sub(r"(?i)\bFig\.", figure_stop, str(text or ""))
    return [
        sentence.replace(figure_stop, "Fig.")
        for sentence in re.split(r"(?<=[.!?])\s+", protected)
    ]


@lru_cache(maxsize=64)
def _source_sentence_records_for_signature(
    path_text: str,
    mtime_ns: int,
    size: int,
) -> tuple[tuple[str, str, int], ...]:
    lines = _source_text_for_signature(path_text, mtime_ns, size).splitlines()
    headings: list[tuple[int, str]] = []
    records: list[tuple[str, str, int]] = []
    paragraph: list[str] = []
    current_page = 0

    def flush() -> None:
        if not paragraph:
            return
        raw = re.sub(r"\s+", " ", " ".join(paragraph)).strip()
        paragraph.clear()
        heading_path = " / ".join(text for _level, text in headings)
        # Some converted PDFs start the bibliography immediately after the
        # conclusion without emitting a References heading.  Do not let an
        # author/year/venue entry (or a whole run of such entries) compete with
        # the paper's own abstract and body as System-A evidence.  System-B has
        # the structured reference index for bibliography navigation.
        if looks_bibliography_entry_context(raw):
            return
        # Keep the whole source paragraph as a candidate as well as its
        # component sentences. Scientific abstracts often state identity,
        # mechanism and result in separate adjacent sentences; selecting only
        # one of them yields a precise-looking but incomplete evidence card.
        if len(raw) >= 48:
            records.append((heading_path, raw, current_page))
        for sentence in _split_source_sentences(raw):
            clean = re.sub(r"\s+", " ", sentence).strip()
            if len(clean) >= 24:
                records.append((heading_path, clean, current_page))

    for line in lines:
        page_match = re.match(r"^\s*<!--\s*kb_page:\s*(\d+)\s*-->\s*$", line)
        if page_match:
            flush()
            current_page = int(page_match.group(1))
            continue
        heading_match = re.match(r"^\s*(#{1,6})\s+(.+?)\s*$", line)
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            text = re.sub(r"\s+", " ", heading_match.group(2)).strip()
            headings[:] = [
                (old_level, old_text)
                for old_level, old_text in headings
                if old_level < level
            ]
            headings.append((level, text))
            continue
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if stripped.startswith(("<!--", "![", "|")):
            continue
        paragraph.append(stripped)
    flush()
    return tuple(records)


def _source_sentence_records(source_path: str) -> list[tuple[str, str, int]]:
    """Parse immutable source records once per file version.

    Citation planning asks several independent evidence selectors to inspect the
    same Markdown source.  Keying the parsed snapshot by mtime and size keeps
    those selectors byte-for-byte identical while still invalidating the cache
    immediately after conversion or repair changes the source.
    """

    signature = _source_file_signature(source_path)
    if signature is None:
        return []
    return list(_source_sentence_records_for_signature(*signature))
