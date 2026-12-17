"""Decide whether a local lookup can use a bibliography as evidence."""
from __future__ import annotations

import re

from kb.evidence_coverage import bibliography_heading
from kb.reference_query_family import strip_negated_reference_trail_requests

_EXCLUDE = re.compile(
    r"(?:不要|无需|不必|去掉|忽略|排除|不含|不包含).{0,9}(?:参考文献|引用列表|文献列表|题录)"
    r"|\b(?:exclude|without|ignore|omit|do not|don't)\b.{0,18}\b(?:references?|bibliography|works cited)\b", re.I,
)
_LOOKUP = re.compile(
    r"(?:参考)?文献\s*(?:第\s*)?[\[【]?\s*\d|(?:参考文献|文献列表|引用列表|题录)(?:里|中|部分|章节|列表|条目|有哪些)"
    r"|(?:打开|列出|查看|显示|查找|定位|跳转到?).{0,12}(?:参考文献|引用列表|文献列表|题录)"
    r"|(?:引用|引自)(?:了|的)?(?:哪些|哪[篇些个项]|谁|什么文献|文献|论文)|(?:哪些|哪篇).{0,10}(?:被引用|被引)"
    r"|(?:参考文献|题录)(?:的)?(?:作者|题名|编号|标题)|(?:列出|查看|查找)(?:所有|全部)?(?:引用|被引)文献"
    r"|\b(?:references?|refs?\.?|citations?)\s*(?:number\s*|no\.\s*)?[\[#]?\s*\d"
    r"|\b(?:reference list|references section|bibliograph(?:y|ic entries)|works cited|cited (?:works?|papers?|articles?|studies))\b"
    r"|\b(?:which|what|list|show|find|open|view|identify|locate)\s+(?:(?:all|the|their|its|this paper's)\s+){0,2}references\b"
    r"|\b(?:who|(?:which|what|list|identify) (?:(?:the|all) )?(?:works?|studies|papers?|articles?|authors?|sources?|books?|publications?))"
    r"\b[^,，]{0,40}\b(?:cited|cites?)\b"
    r"|\bdoi\s*:?\s*10\.\d{4,9}/", re.I,
)
_DIRECT = re.compile(r"(?:references?|refs|citations?|参考文献|文献列表|引用列表|题录)[?？。.]?", re.I)


def asks_for_entries(query: str) -> bool:
    question = strip_negated_reference_trail_requests(query.strip())
    if not question or _EXCLUDE.search(question):
        return False
    if _DIRECT.fullmatch(question):
        return True
    # "What did the authors report? Cite the source" asks for grounding,
    # even if "what" and "cite" are close in the full query.
    return any(_LOOKUP.search(part) for part in re.split(r"[?？。!！;；\n]", question))


def _cover_only(hit: dict) -> bool:
    meta = hit.get("meta") or {}
    if meta.get("page_start") != 1 or meta.get("page_end") != 1 or meta.get("citation_plan_evidence_quote"):
        return False
    text = str(hit.get("text") or "").strip()
    if not text.startswith("# ") or len(text) > 700:
        return False
    from kb.converter.printed_titles import front_matter_line, marked_byline

    title, *lines = (line.strip() for line in text.splitlines() if line.strip())
    if title[2:] != meta.get("heading_path") or not lines or not front_matter_line(lines[-1]):
        return False
    # Older conversions could wrap a starred byline as a display equation.
    body = lines[:-1]
    if len(body) == 3 and body[0] == body[-1] == "$$":
        body = body[1:2]
    return all(front_matter_line(line) or marked_byline(line) for line in body)


def _body_question(query: str) -> bool:
    from kb.agent.excerpt_context import requests_front_matter

    return bool(
        re.search(r"[?？]|如何|怎样|为什么|哪些|多少|什么", query)
        and not requests_front_matter(query)
        and not re.search(r"\b(?:arxiv|preprint|doi|wrote|written by|submitted)\b|预印本|题名|署名|投稿", query, re.I)
    )


def body_positions(query: str, hits: list[dict], *, exact: bool = False) -> list[int]:
    """Keep the original positions so a fallback answer can cite a saved list."""
    from kb.numbered_figures import verified_caption

    # Floats may be printed between bibliography entries. A validated
    # caption is independent of any surrounding reference records.
    positions = [i for i, hit in enumerate(hits) if not bibliography_heading(hit)
                 or verified_caption(hit, (hit.get("meta") or {}).get("citation_plan_evidence_quote"))]
    covers = set() if exact or len(positions) < 2 else {i for i in positions if _cover_only(hits[i])}
    if (covers or len(positions) != len(hits)) and asks_for_entries(query):
        return list(range(len(hits)))
    if covers and _body_question(query):
        def source(i: int) -> str:
            return str((hits[i].get("meta") or {}).get("source_path") or "")

        # Keep every basket member and retain the original citation numbers.
        sources = {source(i) for i in positions if i not in covers and str(hits[i].get("text") or "").strip()}
        sources.discard("")
        return [i for i in positions if i not in covers or source(i) not in sources]
    return positions


def bibliography_notice(zh: bool) -> str:
    if zh:
        return "本次只检出参考文献条目，未找到可核验的正文。请补充研究对象或测量条件后重试。如需查看书目，请直接指定参考文献编号或题名。"
    return ("Only bibliography entries matched. Add the subject or measurement conditions to look for body text, "
            "or ask for a specific reference by number or title.")
