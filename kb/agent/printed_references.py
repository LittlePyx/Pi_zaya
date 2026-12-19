"""Distinguish printed bracket numbers in literal evidence from our citation slots."""
from __future__ import annotations

import re

from kb.excerpt_boundaries import single_page

PRINTED = re.compile(r"\[[0-9][0-9,\-–\s]*\]")
_END = re.compile(r" \[([1-9]\d{0,2})\]\.$")


def _eligible(hit: dict) -> bool:
    meta = hit.get("meta") if isinstance(hit, dict) else None
    if not isinstance(meta, dict):
        return False
    quote = meta.get("local_evidence_excerpt")
    if not isinstance(quote, str) or not PRINTED.search(quote) or len(quote) > 900:
        return False
    if not single_page(meta) or not meta.get("source_path") or meta.get("evidence_ready") is False:
        return False
    if any(meta.get(key) for key in ("citation_plan_evidence_quote", "local_table_row",
                                     "local_figure_tag", "local_numbered_estimate", "local_symbol_sentence")):
        return False
    # A Markdown link, a label definition or an existing UI anchor is not plain prose.
    # A spaced parenthetical containing another printed citation is prose.
    # Never allow a compact link, URL or an arbitrary destination through.
    guarded = re.sub(
        r"(?<=\]) +\((?:and|or|see|also|including) [\w ,\-]{1,64}\[\d{1,4}\]\)", " ", quote, flags=re.I,
    )
    if re.search(r"\]\s*[(\[]|\]\s*:|!\[|#kb-cite-|\\\[", guarded):
        return False
    return " ".join(quote.split()) in " ".join(str(hit.get("text") or "").split())


def mark_printed_numbers(hits: list[dict]) -> list[dict]:
    """Opt in only new direct answers. Saved answers retain their original formatting."""
    return [{**h, "meta": {**h["meta"], "local_printed_numbers": True}} if _eligible(h) else h
            for h in hits]


def preserves_numbers(hit: dict) -> bool:
    meta = hit.get("meta") if isinstance(hit, dict) else None
    return isinstance(meta, dict) and meta.get("local_printed_numbers") is True and _eligible(hit)


def verification_text(answer: str, hits: list[dict]) -> str:
    """Ignore printed numbers only inside an exactly reproducible, bound source line."""
    if not isinstance(answer, str) or not any(preserves_numbers(h) for h in hits):
        return answer
    from .tools import _extract_readable_evidence_sentence, _format_grounded_evidence_bullet

    lines = answer.split("\n")
    for i, line in enumerate(lines):
        marker = _END.search(line) if line.startswith("- ") else None
        if not marker or (n := int(marker[1])) > len(hits):
            continue
        hit = hits[n - 1]
        if not preserves_numbers(hit) or not any(
            line == _format_grounded_evidence_bullet(n, hit, prefer_zh=zh) for zh in (False, True)
        ):
            continue
        displayed = _extract_readable_evidence_sentence(hit)
        prefix = line[:marker.start()]
        if displayed and prefix.endswith(displayed):
            lines[i] = prefix[:-len(displayed)] + PRINTED.sub(" ", displayed) + line[marker.start():]
    return "\n".join(lines)
