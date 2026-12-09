from __future__ import annotations

import re

from kb.citation_marker_context import numeric_marker_is_content
from kb.citation_table_context import cited_table_cell_span
from kb.citation_clause_boundaries import explicit_clause_boundaries
from kb.quoted_source_detail import quoted_detail_context

_CITATION_TARGET = r'\(\#[^\s)]+(?:\s+"[^"]*")?\)'
_ROUTED_CITATION = r'\[\[(?:SUPPORT|CITE):[^\]\n]+\]\]'
_DEFINITION_BRIDGE = (
    r"(?<=不是逐像素独立的)，(?=\s*(?:\[\d{1,4}\](?:" + _CITATION_TARGET + r")?\s*)*即(?:相邻|邻近)像素[^。；\n]{0,25}(?:依赖|相关))|"
    r",(?=\s*(?:\[\d{1,4}\](?:" + _CITATION_TARGET + r")?\s*)*"
    r"(?:(?:giving|yielding|producing|creating|forming|(?:the\s+(?:method|procedure)|we(?:\s+then)?)\s+(?:creates?|forms?))"
    r"\b[^.;\n]{0,160}(?:\\triangleq|:=|≜|\b[A-Z]\s*=)|"
    r"where\s+\$?[A-Z]\$?\s+is\s+(?:(?:the\s+)?(?:observed|single)\s+noisy\s+realization\s+and\s+\$?[A-Z]\$?\s+is\s+)?(?:an?\s+)?(?:additional\s+)?synthetic\s+noise\s+sample\b))"
)


def split_definition_bridges(text: str) -> list[str]:
    boundaries = [0, *explicit_clause_boundaries(text)]
    for match in re.finditer(_DEFINITION_BRIDGE, text, re.I):
        position = match.start()
        if (not numeric_marker_is_content(text, position)
                and text[:position].count('(') == text[:position].count(')')
                and text[:position].count('"') % 2 == 0):
            suffix = re.match(r'(?:\s*\[\d{1,4}\](?:' + _CITATION_TARGET + r')?)*', text[match.end():])
            boundaries.append(match.end() + suffix.end())
    boundaries.append(len(text))
    boundaries = sorted(set(boundaries))
    return [text[a:b].strip() for a, b in zip(boundaries, boundaries[1:]) if text[a:b].strip()]


def citation_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Keep closing quotes/citations with their sentence and protect abbreviations."""
    boundaries = [0]
    links = [m.span() for m in re.finditer(r'\[\d{1,4}\]' + _CITATION_TARGET + r'|\[[^\]\n]*\]\([^\n)]*\)|' + _ROUTED_CITATION, text)]
    for match in re.finditer(r'[。！？!?；;\n]|[，,](?=\s*(?:其中|where\b)[^。；;\n]{0,180}(?:表示|定义为|denotes?\b|defined\b))|,(?=\s*(?:\[\d{1,4}\](?:\(\#[^\n)]*\))?\s*)?\s+with\b)|\.(?=\s|["\u201d\u2019\']|\[|$)' + '|' + _DEFINITION_BRIDGE, text, re.I):
        position = match.start()
        if numeric_marker_is_content(text, position) or any(a <= position < b for a, b in links):
            continue
        if match[0] in ',，' and (text[:position].count('(') != text[:position].count(')')
                                or text[:position].count('"') % 2):
            continue
        if match[0] == '.' and re.search(
            r'(?i)(?:\b(?:e\.g|i\.e|et\s+al|eq|fig|dr|vs)|\b[A-Z])\.$', text[:position+1],
        ):
            continue
        end = match.end()
        suffix = re.match(r'''["\u201d\u2019']*(?:\s*(?:\[\d{1,4}\](?:''' + _CITATION_TARGET + r')?|' + _ROUTED_CITATION + r'))*', text[end:])
        end += suffix.end()
        if end > boundaries[-1]:
            boundaries.append(end)
    if boundaries[-1] != len(text):
        boundaries.append(len(text))
    boundaries = sorted(set([*boundaries, *explicit_clause_boundaries(text)]))
    return list(zip(boundaries, boundaries[1:]))


def citation_sentence_context(text: str, start: int, end: int) -> str:
    quoted=quoted_detail_context(text,start,end)
    if quoted:
        return quoted
    cell = cited_table_cell_span(text,start,end)
    if cell:
        left,right = cell
        return citation_sentence_context(text[left:right],start-left,end-left)
    left, right = next(((a, b) for a, b in citation_sentence_spans(text)
                        if a <= start < b and end <= b), (0, len(text)))
    # A colon or an explicit "proposition yields" introduces the immediately
    # following display, even when the model put its marker before the math.
    # Include it in the support check; do not let a definition caption certify
    # a theorem's loss identity. No intervening paragraph or heading is crossed.
    intro=text[left:right]
    plain=re.sub(r'\[\d{1,4}\](?:' + _CITATION_TARGET + r')?', '', intro).strip()
    if re.match(r'^(?:原文等式\s*/\s*)?Source\s+equation\b',plain,re.I):
        preceding=re.search(r'(\$\$(?:(?!\$\$)[\s\S])*?\$\$)\s*$',text[:left])
        if preceding:
            return preceding[1]
    display=re.match(r'\s*\$\$[\s\S]*?\$\$',text[right:])
    own_note=bool(display and re.match(r'\s*(?:原文等式\s*/\s*)?Source\s+equation\s*\[\d{1,4}\]',text[right+display.end():],re.I))
    if display and not own_note and re.search(r'[:：]\s*$|\b(?:proposition|theorem)\s+(?:yields?|gives?|implies?)\s*$',plain,re.I):
        right+=display.end()
    # A trailing causal qualifier shares its uncited antecedent. A citation
    # after 'since ...' must not certify only the easier consequence while
    # silently omitting the preceding performance/comparison assertion.
    if (re.match(r'\s*(?:since|because|therefore|thus|hence)\b|\s*(?:因为|因此|所以|由于|这段证据|该段证据)', text[left:right], re.I)
            or re.search(r'不放宽(?:这一|该)(?:独立性)?假设',text[left:right])):
        paragraph = text.rfind('\n', 0, left) + 1
        prior = list(re.finditer(r'\[\d{1,4}\](?:' + _CITATION_TARGET + r')?|' + _ROUTED_CITATION, text[paragraph:left]))
        prior = [m for m in prior if not numeric_marker_is_content(text, paragraph + m.start())]
        left = paragraph + (prior[-1].end() if prior else 0)
        if prior:
            left += len(re.match(r'[\s.;。；]*', text[left:right])[0])
    part = text[left:right]
    if re.match(r'\s*it\s+is\b',part,re.I):
        before=text[text.rfind('\n',0,left)+1:left]
        before=re.sub(r'\[\d{1,4}\](?:' + _CITATION_TARGET + r')?', '', before)
        roles={m[0].lower().replace("'s",'').replace('’s','') for m in re.finditer(r'\btraining\s+target\b|\bnetwork[’\x27]?s?\s+(?:raw\s+)?(?:input|output)\b|\braw\s+output\b',before,re.I)}
        if roles=={'training target'}:
            return re.sub(r'^(\s*)it\b',r'\1the training target',part,flags=re.I).strip()
    return text[left:right].strip()
