from __future__ import annotations

import re

from kb.citation_marker_context import numeric_marker_is_content
from kb.citation_sentences import citation_sentence_spans
from kb.evidence_term_mapping import specific_method_identities
from kb.claim_source_scope import explicit_owned_comparison_clause


def complete_collective_citations(markdown: str, rows: list[dict], plan: dict | None) -> str:
    """Bind an explicit two-paper assertion to both already provided sources.

    This only reuses existing links and physically verified literal excerpts.
    Unknown comparison scope or paragraph budget cannot authorize completion.
    """
    from api.citation_display_registry import (
        _ANSWER_CITATION_LINK_RE, _citation_claim_context, _system_a_detail,
        system_a_source_key,
    )
    from api.citation_occurrence_support import verified_occurrence_candidates

    if not isinstance(plan, dict):
        return markdown
    sources = {system_a_source_key(s) for s in plan.get('slots', [])
               if isinstance(s, dict) and s.get('preferred_system') == 'system_a'
               and s.get('source_path')}
    cap = (plan.get('per_paragraph_budget') or {}).get('system_a')
    if len(sources) != 2 or not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        return markdown
    by_anchor = {str(r.get('anchor') or ''): r for r in rows if _system_a_detail(r)}
    links = [m for m in _ANSWER_CITATION_LINK_RE.finditer(markdown)
             if m[2] in by_anchor and not numeric_marker_is_content(markdown, m.start())]
    existing = {m[2]: m[0] for m in links}
    collective=r'\bboth\s+(?:papers|studies|methods)\b|两篇论文(?:都|均|的)|两者(?:可以|可)?并存'
    def resolved_pair_pronoun(claim: str, before: int) -> bool:
        if not re.match(r'\s*(?:(?:因此|所以)|(?:therefore|thus)\s+)?(?:它们|they\b)',claim,re.I):
            return False
        for a,b in citation_sentence_spans(markdown[:before]):
            antecedent=[m for m in links if a<=m.start() and m.end()<=b]
            if not antecedent:
                continue
            context=_citation_claim_context(markdown,antecedent[0].start(),antecedent[0].end())
            if (re.search(collective,context,re.I)
                    and {system_a_source_key(by_anchor[m[2]]) for m in antecedent}==sources
                    and all(verified_occurrence_candidates(by_anchor[m[2]],[by_anchor[m[2]]],context) for m in antecedent)):
                return True
        return False
    edits = []
    def named_comparison(claim: str) -> bool:
        return len(specific_method_identities(claim))==2 and {
            system_a_source_key(row) for row in rows
            if explicit_owned_comparison_clause(claim,str(row.get('source_name') or ''))!=claim
        }==sources
    paragraph_usage = {}
    relocated = set()
    # A joint premise can precede a therefore-clause whose lone marker would
    # otherwise look like one paper establishing the whole comparison. Move
    # that marker to the independently verified premise and complete the pair.
    # The consequence stays prose; neither it nor a missing source gains proof.
    for paragraph in re.finditer(r'(?:^|\n\n)([^\n]+)', markdown):
        line = paragraph[1]
        bridge = re.search(r'[,，](?=\s*(?:therefore\b|thus\b|hence\b|因此|所以))', line, re.I)
        if not bridge:
            continue
        premise = line[:bridge.start()]
        if not re.search(r'\bboth\s+(?:papers|studies|methods)\b|两篇论文(?:都|均|的)', premise, re.I):
            continue
        at = paragraph.start(1) + bridge.start()
        if numeric_marker_is_content(markdown, at) or re.search(r'\[\d{1,5}\]|\[\[(?:CITE|SUPPORT):', premise):
            continue
        group = [m for m in links if paragraph.start(1) <= m.start() < paragraph.end(1)]
        if len(group) > 1 or cap < 2 or (group and group[0].start() < at):
            continue
        supported = {}
        for row in rows:
            key = system_a_source_key(row)
            if (key in sources and row.get('anchor') in existing
                    and verified_occurrence_candidates(row, [row], premise)):
                supported.setdefault(key, row)
        if sources != supported.keys() or (group and system_a_source_key(by_anchor[group[0][2]]) not in sources):
            continue
        # A preceding guard may already have removed the unsupported donor.
        # Both existing, independently verified sources are still required.
        ordered = list(supported)
        if group:
            donor = system_a_source_key(by_anchor[group[0][2]])
            ordered = [donor, *sorted(sources - {donor})]
            edits.append((group[0].start(), group[0].end(), ''))
            relocated.add(group[0].start())
        edits.append((at, at, ' ' + ' '.join(existing[supported[k]['anchor']] for k in ordered)))
        paragraph_usage[paragraph.start(1)] = 2
    spans=list(citation_sentence_spans(markdown))
    for paragraph in re.finditer(r'[^\n]+',markdown):
        plain=_ANSWER_CITATION_LINK_RE.sub('',paragraph[0])
        if (not plain.lstrip().startswith(('>','```','~~~','|'))
                and named_comparison(plain)
                and sum(paragraph.start()<=m.start()<paragraph.end() for m in links)==1):
            spans=[(a,b) for a,b in spans if not paragraph.start()<=a<b<=paragraph.end()]
            spans.append((paragraph.start(),paragraph.end()))
    for left, right in sorted(spans):
        group = [m for m in links if left <= m.start() and m.end() <= right]
        if not group or any(m.start() in relocated for m in group):
            continue
        claim = _citation_claim_context(markdown, group[0].start(), group[0].end())
        sentence_claim=_ANSWER_CITATION_LINK_RE.sub('',markdown[left:right]).strip()
        if named_comparison(sentence_claim):
            claim=sentence_claim
        if not named_comparison(claim) and not re.search(collective, claim, re.I) and not resolved_pair_pronoun(claim,left):
            continue
        # A third named source or an unrelated existing link is not the pair
        # declared by this plan. Do not infer a different comparison scope.
        current_sources = {system_a_source_key(by_anchor[m[2]]) for m in group}
        if not current_sources <= sources:
            continue
        supported = {}
        for row in rows:
            key = system_a_source_key(row)
            if (key in sources and row.get('anchor') in existing
                    and verified_occurrence_candidates(row, [row], claim)):
                supported.setdefault(key, row)
        missing = sources - current_sources
        boundary = markdown.rfind('\n\n', 0, group[0].start())
        paragraph_start = boundary + 2 if boundary >= 0 else 0
        paragraph_end = markdown.find('\n\n', group[-1].end())
        if paragraph_end < 0:
            paragraph_end = len(markdown)
        used = paragraph_usage.setdefault(paragraph_start, sum(
            paragraph_start <= m.start() < paragraph_end for m in links))
        current_verified = all(verified_occurrence_candidates(by_anchor[m[2]], [by_anchor[m[2]]], claim) for m in group)
        if sources != supported.keys() or not current_verified or used + len(missing) > cap:
            # A single paper must not appear to establish an assertion about
            # both. Preserve the prose and all independently cited facts.
            edits.extend((m.start(), m.end(), '') for m in group)
            paragraph_usage[paragraph_start] -= len(group)
        elif missing:
            addition = ' ' + ' '.join(existing[supported[k]['anchor']] for k in sorted(missing))
            edits.append((group[-1].end(), group[-1].end(), addition))
            paragraph_usage[paragraph_start] += len(missing)
    for start, end, replacement in sorted(edits, reverse=True):
        markdown = markdown[:start] + replacement + markdown[end:]
    return markdown
