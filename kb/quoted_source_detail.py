from __future__ import annotations

import re
from kb.citation_marker_context import numeric_marker_is_content

_LABEL = r'(?:Source-grounded detail:|已核对的原文要点：)'
_CITE = r'\[\d{1,4}\](?:\(\#[^\n)]*\))?'
_DETAIL = re.compile(r'\s*'+_LABEL+r'\s*["“](?P<literal>[^"“”\n]{40,1800})["”]\s*(?P<cites>(?:'+_CITE+r'\s*)+)[.。]?\s*$',re.I)


_LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
})


def plain_source_label(text: str) -> str:
    """Normalize only a Markdown caption label and PDF Latin ligatures/hyphens, preserving all body notation."""
    norm = re.sub(r"[\u2010-\u2015\u2212]", "-", str(text or "").translate(_LIGATURES))
    return re.sub(r'\*\*((?:Figure|Table)\s+\d+[a-z]?\.)\*\*',r'\1',norm)


def detail_literal(text: str) -> str:
    match=_DETAIL.fullmatch(text)
    return match['literal'] if match else ''


def quoted_detail_context(text: str, start: int, end: int) -> str:
    """Keep a server-labelled whole quotation with its following citation.

    This supplies context only; literal, physical and scientific support checks
    still decide the link. Extra assertions, fences and paragraph crossings do
    not enter this path. A number inside the quoted source is not its citation.
    """
    if numeric_marker_is_content(text,start):
        return ''
    left=text.rfind('\n',0,start)+1
    right=text.find('\n',end)
    right=len(text) if right<0 else right
    paragraph=text[left:right]
    match=_DETAIL.fullmatch(paragraph)
    if match and left+match.start('cites')<=start and end<=left+match.end('cites'):
        return paragraph.strip()
    return ''


def literal_detail_candidates(claim: str, candidates: dict) -> dict:
    """Resolve a quoted excerpt by literal text, never by retrieval order."""
    quote=detail_literal(claim)
    if not quote:
        return candidates
    # Rendering changes spaces around mathematical punctuation. Match the
    # literal token stream, retaining word boundaries, variable case and every
    # operator; all physical and scientific support checks still apply.
    flat=lambda text:tuple(re.findall(r'\w+|[^\w\s]',plain_source_label(text)))
    literal=flat(quote)
    streams={k:flat(p['text']) for k,p in candidates.items()}
    exact={k:candidates[k] for k,tokens in streams.items() if literal==tokens}
    return exact or {k:candidates[k] for k,tokens in streams.items()
                     if any(tokens[i:i+len(literal)]==literal
                            for i in range(len(tokens)-len(literal)+1))}
