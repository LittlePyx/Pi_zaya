"""Recover a clipped sentence only inside the cited passage and its live physical page."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

from api import deps
from kb.agent.excerpt_context import detached_cells, title_or_ticks
from kb.evidence_coverage import bibliography_fragment, bibliography_heading
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_BINDING, MAX_PREVIEW, SENTENCE_SPLIT
from kb.library_paths import resolve_library_paths
from kb.path_safety import resolve_existing_file_under_roots
from kb.retrieval_source_scope import source_path_key
from kb.source_blocks import build_source_blocks
from kb.visible_evidence_review import VisibleExcerpt


_PAGE = re.compile(r"(?im)^[ \t]*<!--[ \t]*kb_page[ \t]*:[ \t]*(\d{1,5})[ \t]*-->[ \t]*$")
_END = re.compile(r"""[.!?。！？][”’"')）\]]*$""")
_OBJECT = re.compile(
    r"(?im)^[ \t]*(?:[•●◆]|[-*+]\s|\d+[.)]\s|(?:fig(?:ure)?\.?|table)\s*\w?\d|[表图]\s*\d)"
    r"|[|<>\x60\t]|\[\s*\d+[\d, –-]*\]|…|\.{3}|\.\d+\s+(?=[A-Z][a-z]+\b[,:])"
    r"|\b(?:\d+(?:\.\d+)?[ \t]+){3,}\d"
)
_OTHER = ("structured_kind", "local_excerpt_joined", "local_excerpt_gaps", "citation_plan_evidence_quote",
          "local_figure_tag", "local_equation_image", "local_numbered_estimate", "local_table_row",
          "local_companion_of", "local_page_context_of", "conversion_fallback_kind", "conversion_fallback_kinds")


def _unique(text: str, quote: str) -> bool:
    return (start := text.find(quote)) >= 0 and text.rfind(quote) == start


def _sentence(hit: dict, quote: str) -> str:
    meta = hit["meta"]
    left = meta.get("excerpt_left_clipped", False)
    right = meta.get("excerpt_right_clipped", False)
    if (type(left) is not bool or type(right) is not bool or not (left or right)
            or meta.get("local_evidence_excerpt") != quote or not 8 <= len(quote) <= MAX_PREVIEW
            or any(meta.get(key) for key in _OTHER) or bibliography_heading(hit)):
        return ""
    text = str(hit.get("text") or "")
    if len(text) > 32000 or not _unique(text, quote):
        return ""
    full = next((s.strip() for s in SENTENCE_SPLIT.split(text) if quote in s), "")
    if (not MAX_PREVIEW < len(full) <= MAX_BINDING or not _END.search(full) or not full[0].isalpha()
            or BLOCK_BOUNDARY.search(full) or _OBJECT.search(full) or bibliography_fragment(full)
            or title_or_ticks(full) or detached_cells(full) or full.count("$") % 2
            or (len(re.findall(r"\b[a-z]{2,}\b", full, re.I)) < 6 and not re.search(r"[\u3400-\u9fff]{4}", full))
            or any(len(line.strip()) < 35 for line in full.splitlines()[:-1])
            or (left, right) != (not full.startswith(quote), not full.endswith(quote))):
        return ""
    return full


def _page_text(path: Path, page: int) -> str:
    if path.suffix.lower() != ".md" or not 0 < path.stat().st_size <= 16 * 1024 * 1024:
        return ""
    text = path.read_text(encoding="utf-8-sig")
    markers = list(_PAGE.finditer(text))
    hits = [i for i, m in enumerate(markers) if int(m[1]) == page]
    if len(hits) != 1:
        return ""
    i = hits[0]
    end = markers[i+1].start() if i+1 < len(markers) else len(text)
    body = text[markers[i].start():end]
    return "" if re.search(r"<!--\s*kb_page\b", text[markers[i].end():end], re.I) else body


def _matches(source, page, sentence, quote, cache):
    key = (source, page)
    if key not in cache:
        root = resolve_library_paths(deps.get_settings(), deps.load_prefs()).md_dir
        path = resolve_existing_file_under_roots(source, [root])
        body = _page_text(path, page) if path else ""
        if not body or len(body) > 256000:
            return False
        cache[key] = body, build_source_blocks(body, doc_id="local")
    body, blocks = cache[key]
    if not _unique(body, quote) or sentence not in body:
        return False
    return any(b["kind"] == "paragraph" and b.get("page_start") == b.get("page_end") == page
               and not bibliography_heading({"meta": b})
               and sentence in (s.strip() for s in SENTENCE_SPLIT.split(b["raw_text"])) for b in blocks)


def complete_sentences(
    meta: dict, visible: list[VisibleExcerpt], bound: dict[str, dict], slots: list[dict],
) -> list[dict]:
    """Offer read-only context, never expand a selection or replace the quote itself."""
    trace = meta.get("agent_trace")
    context = trace.get("context") if isinstance(trace, dict) else None
    if not isinstance(context, dict) or type(meta.get("refs_user_msg_id")) is not int:
        return []
    scope = context.get("query_scope")
    count = context.get("selected_research_context_count")
    if (scope not in ("library", "current_paper") or scope != context.get("requested_query_scope")
            or type(count) is not int or count != 0 or len(visible) > 4):
        return []
    ranks = Counter(v.rank for v in visible)
    cache, result = {}, []
    for item in visible:
        if ranks[item.rank] != 1:
            continue
        hit, slot = bound[item.anchor], slots[item.rank - 1]
        page, path, quote = slot["page_start"], slot["source_path"], slot["evidence_quote"]
        if scope == "current_paper" and source_path_key(path) != source_path_key(context.get("current_source_path")):
            continue
        if (not path or type(page) is not int or page < 1 or type(slot["candidate_hits"][0]) is not int
                or type(hit["meta"].get("ref_answer_citation_num")) is not int
                or any(type(n) is not int or n != page for n in (
                    slot["page_end"], hit["meta"].get("page_end"), hit["meta"].get("page_start")))):
            continue
        try:
            if not (sentence := _sentence(hit, quote)):
                continue
            shown = item.text.strip("…")
            if shown != " ".join(quote.split()).strip(" :;,.。；："):
                continue
            if _matches(path, page, sentence, quote, cache):
                result.append(dict(anchor=item.anchor, slot=item.rank, page=page, sentence=sentence))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            # A stale file must not disable independent cards in a saved turn.
            continue
    return result
