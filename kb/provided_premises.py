from __future__ import annotations

from pathlib import Path
import re

from kb.citation_marker_context import numeric_marker_is_content
from kb.citation_sentences import citation_sentence_spans
from kb.n2n_target_condition import _verified_block


def _source_identity(value: str) -> str:
    return str(Path(value).resolve()).replace('\\', '/').casefold()


def supplied_passage_prefix(row: dict) -> dict:
    """Keep complete supplied sentences before a preview's truncation marker.

    Callers must still verify the remaining literal text and every locator.
    This cannot restore a missing tail or repair a displayed citation quote.
    """
    text = str(row.get('text') or '')
    prefix = re.sub(r'(?:\.{3}|…)\s*$', '', text)
    if prefix != text:
        ends = [end for start, end in citation_sentence_spans(prefix)
                if re.sub(r'(?:\s*\[\d+\])+\s*$', '', prefix[start:end]).rstrip(" \n\r\t\"'”’").endswith(('.', '!', '?', '。', '！', '？', ';', '；'))]
        prefix = prefix[:ends[-1]].strip() if ends else ''
    return {**row, 'text': prefix}


def attach_supplied_source_passages(plan: dict, hits: list[dict]) -> dict:
    """Carry independently verified retrieved paragraphs into claim auditing.

    The primary quote and locator stay unchanged. Each supplementary passage
    keeps its own coordinates; no missing preview tail or new source is read.
    """
    result = dict(plan)
    slots = []
    for original in plan.get('slots') or []:
        if not isinstance(original, dict):
            slots.append(original)
            continue
        slot = dict(original)
        slots.append(slot)
        source = str(slot.get('source_path') or '')
        if slot.get('preferred_system') != 'system_a' or not source or not slot.get('evidence_quote'):
            continue
        if slot.get('block_id') and not _verified_block(source, {**slot, 'text': slot['evidence_quote']}):
            continue
        children = list(slot.get('direct_source_evidence') or [])
        named = {row.get('block_id') for row in [slot, *children] if isinstance(row, dict)}
        verified = []
        for hit in hits:
            meta = hit.get('meta') or {}
            if _source_identity(str(meta.get('source_path') or '')) != _source_identity(source):
                continue
            for row in meta.get('source_passages') or []:
                if not isinstance(row, dict) or row.get('block_id') in named:
                    continue
                if not all(row.get(k) for k in ('block_id','anchor_id','heading_path','page_start','page_end')):
                    continue
                candidate = supplied_passage_prefix(row)
                text = candidate['text']
                block = _verified_block(source, candidate)
                if block and 40 <= len(text) <= 1800 and text in str(block.get('raw_text') or ''):
                    verified.append({**candidate, 'source_path':source})
                    named.add(row['block_id'])
        if verified:
            slot['direct_source_evidence'] = [*children, *verified]
            slot['source_evidence_quotes'] = list(dict.fromkeys([
                *(slot.get('source_evidence_quotes') or []), *(row['text'] for row in verified),
            ]))
    if 'slots' in result:
        result['slots'] = slots
    return result


def _provided_cited_passages(answer: str, *, citation_plan: dict | None, answer_hits: list[dict] | None, slot_hit_numbers, requested_sources: set[str] | None = None) -> list[dict]:
    """Return only supplied literal passages of an already cited local source."""
    hits = list(answer_hits or [])
    numbers = {int(m[1]) for m in re.finditer(r'(?<!\[)\[(\d{1,4})\](?!\])', answer)
               if 0 < int(m[1]) <= len(hits) and not numeric_marker_is_content(answer, m.start())}
    if not numbers and not requested_sources:
        return []
    result = []
    seen = set()
    for slot in (citation_plan or {}).get('slots') or []:
        if not isinstance(slot, dict) or slot.get('preferred_system') != 'system_a' or not slot.get('source_path'):
            continue
        source = str(slot['source_path'])
        eligible = [int(n) for n in slot_hit_numbers(slot, hits) if 0 < int(n) <= len(hits) and (int(n) in numbers or _source_identity(source) in (requested_sources or set()))
                    and _source_identity(str((hits[int(n)-1].get('meta') or {}).get('source_path') or '')) == _source_identity(source)]
        if not eligible:
            continue
        planned = [slot, *(slot.get('direct_source_evidence') or [])]
        named_blocks = {row.get('block_id') for row in planned if isinstance(row, dict)}
        # Ordinary retrieved passages also carry complete physical locators.
        # An invalid named plan row must never be rescued by its duplicate.
        supplied = [supplied_passage_prefix(row) for number in eligible
                    for row in (hits[number-1].get('meta') or {}).get('source_passages', [])
                    if isinstance(row, dict) and row.get('block_id') not in named_blocks]
        for row in [*planned, *supplied]:
            if not isinstance(row, dict) or not all(row.get(k) for k in ('block_id','anchor_id','heading_path','page_start','page_end')):
                continue
            if row.get('source_path') and _source_identity(str(row['source_path'])) != _source_identity(source):
                continue
            quote = str(row.get('evidence_quote') or row.get('text') or '')
            block = _verified_block(source, {**row, 'text':quote})
            key = (_source_identity(source), row['block_id'], quote)
            if not block or quote not in str(block.get('raw_text') or '') or key in seen:
                continue
            seen.add(key)
            result.append(dict(source_path=source, quote=quote, number=eligible[0]))
    return result
