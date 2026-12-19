"""Bind direct local excerpts to their original slots without interpreting labels as claims."""
from __future__ import annotations

import hashlib
import re
from typing import Any

from api.citation_marker_integrity import reconcile_render_packet
from api.local_equation_locations import bind_location, reader_locations
from api.local_paragraph_locations import bind_paragraph
from api.local_sentence_context import complete_sentences
from api.message_render_contract import project_render_packet_to_record
from api.source_card_contract import card_with_literal_excerpt
from kb.agent.printed_references import PRINTED, preserves_numbers
from kb.citation_card import compose_citation_card
from kb.evidence_tables import (
    implicit_table_query, link_table_questions, page_key, prose_mentions, table_request, verified_table_row,
)
from kb.grouped_table_evidence import grouped_request, requested_group
from kb.parameter_table_evidence import requested_parameter
from kb.markdown_rendering import _md_to_plain_text, _normalize_copy_citation_links
from kb.paper_guide_contracts import _build_paper_guide_render_packet_model, _paper_guide_model_dump
from kb.retrieval_source_scope import source_path_key
from kb.source_filters import is_temporary_source_path
from kb.visible_evidence_review import VisibleExcerpt, review_visible_excerpts


_BULLET_END = re.compile(r" \[([1-9]\d{0,2})\]\.$")


def build_local_evidence_system_a_plan(hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    from kb.agent.local_passage import local_evidence_quote

    numbered_hits: list[dict[str, Any]] = []
    slots: list[dict[str, Any]] = []
    canonical_paths: list[str] = []
    unpaginated = {}
    for idx, raw_hit in enumerate(hits, start=1):
        hit = dict(raw_hit)
        meta = dict(hit.get("meta") or {}) if isinstance(hit.get("meta"), dict) else {}
        meta["ref_answer_citation_num"] = idx
        hit["meta"] = meta
        numbered_hits.append(hit)
        src_path = str(meta.get("source_path") or hit.get("source_path") or "").strip()
        src_name = str(meta.get("source_name") or hit.get("source_name") or "").strip()
        canonical_paths.append(src_path)
        slots.append({
            "claim_type": "paper_evidence",
            "preferred_system": "system_a",
            "topic": str(meta.get("heading_path") or src_name or ""),
            "candidate_hits": [idx],
            "source_path": src_path,
            "source_name": src_name,
            "heading_path": str(meta.get("heading_path") or ""),
            "evidence_quote": local_evidence_quote(hit),
            "block_id": str(meta.get("block_id") or ""),
            "anchor_id": str(meta.get("anchor_id") or ""),
            "anchor_kind": str(meta.get("anchor_kind") or ""),
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
        })
        bind_location(slots[-1], hit)
        bind_paragraph(slots[-1], hit, unpaginated)
        if row := verified_table_row(hit, slots[-1]["evidence_quote"]):
            slots[-1]["table_context"] = row.display()
    budget_n = max(4, len(numbered_hits))
    plan = {
        "version": 1,
        "source": "local_evidence_turn",
        "intent": "direct_local_evidence",
        "system_a_enabled": True,
        "system_b_enabled": False,
        "budget": {"system_a": budget_n, "system_b": 0},
        "per_paragraph_budget": {"system_a": budget_n, "system_b": 0},
        "route_policy": {
            "system_a": "retrieved_paper_text_only",
            "system_b": "disabled",
        },
        "slots": slots,
    }
    return numbered_hits, plan, canonical_paths


def _bound_passage(n: int, hit: dict, slot: dict, path: str) -> bool:
    meta = hit["meta"]
    quote = slot["evidence_quote"].strip()
    located = any(slot[key] for key in ("page_start", "block_id", "anchor_id", "heading_path"))
    if (meta.get("ref_answer_citation_num") != n or meta.get("evidence_ready") is False
            or not located or not quote or is_temporary_source_path(path)):
        return False
    if meta.get("local_table_row") and not slot.get("table_context"):
        return False
    return " ".join(quote.split()) in " ".join(str(hit.get("text") or "").split())


def _bound_bullet(line: str, n: int, hit: dict, slot: dict, path: str) -> bool:
    from kb.agent.tools import _format_grounded_evidence_bullet

    if not _bound_passage(n, hit, slot, path):
        return False
    meta = hit["meta"]
    quote = slot["evidence_quote"].strip()
    # Reproduce the entire displayed line from the very same bounded quote,
    # including page range, abbreviations and clipping. An edited number,
    # neighbouring passage, or label alone cannot authorize a citation.
    # Revalidate structural boundaries on the original source. Replacing
    # the chunk by the quote would discard the caption's image, or turn
    # any substring into an apparent complete sentence or display row.
    if meta.get("local_figure_tag") or meta.get("local_numbered_estimate") or meta.get("local_symbol_sentence"):
        if quote != (meta.get("citation_plan_evidence_quote") or meta.get("local_evidence_excerpt")):
            return False
        return any(line == _format_grounded_evidence_bullet(n, hit, prefer_zh=zh) for zh in (False, True))
    bounded = {**hit, "text": quote, "meta": dict(meta)}
    for key in ("local_evidence_excerpt", "citation_plan_evidence_quote"):
        if meta.get(key):
            bounded["meta"][key] = quote
    return any(line == _format_grounded_evidence_bullet(n, bounded, prefer_zh=zh) for zh in (False, True))


def _other_pages(
    shown: list[VisibleExcerpt], hits: list[dict], slots: list[dict], expected: list[dict], paths: list[str],
) -> list[dict]:
    """Offer page navigation for already cited papers without authorizing extra citations."""
    from kb.evidence_coverage import bibliography_fragment, ranking_body

    visible = {v.rank for v in shown}
    if (len(shown) != 4 or len(visible) != 4 or not 4 < len(hits) <= 6 or slots != expected or not all(paths)
            or paths != [s["source_path"] for s in expected]):
        return []

    def physical_page(index: int) -> int:
        # A stale JSON boolean or float can compare equal to an integer in Python.
        for row in (slots[index - 1], expected[index - 1]):
            a, b = row["page_start"], row["page_end"]
            if type(a) is not int or a < 1 or type(b) is not int or b != a:
                return 0
        return slots[index - 1]["page_start"]

    owners = {}
    seen = set()
    quotes = set()
    for item in shown:
        slot = slots[item.rank - 1]
        path = slot["source_path"]
        start = physical_page(item.rank)
        if not start:
            return []
        owners.setdefault(path, item.anchor)
        seen.add((path, start))
        quotes.add((path, " ".join(slot["evidence_quote"].split())))
    pages = []
    for n, (slot, hit, path) in enumerate(zip(slots, hits, paths), 1):
        if n in visible or path not in owners:
            continue
        meta, page = hit["meta"], physical_page(n)
        quote = " ".join(slot["evidence_quote"].split())
        if (not page or (path, page) in seen or (path, quote) in quotes or not 8 <= len(quote) <= 900
                or meta.get("structured_kind") or meta.get("local_table_row")
                or not ranking_body(hit, "") or bibliography_fragment(quote)
                or not _bound_passage(n, hit, slot, path)
                or slot["evidence_quote"] != meta.get("local_evidence_excerpt")):
            continue
        seen.add((path, page))
        quotes.add((path, quote))
        # The frontend reuses the verified source occurrence and saved slot.
        # No new path, copied passage, review anchor or citation enters the packet.
        pages.append({"source_anchor": owners[path], "slot": n, "page": page})
    return pages


def _direct_card(slot: dict, hit: dict, n: int, number: int, anchor: str, locale: str) -> dict:
    from kb.agent.tools import _extract_readable_evidence_sentence, _source_name

    quote = slot["evidence_quote"].strip()
    name = _source_name(hit)
    start, end = slot.get("page_start"), slot.get("page_end")
    page = (f"pp. {start}–{end}" if end and end != start else f"p. {start}") if start else ""
    location = " · ".join(filter(None, (slot["heading_path"], page)))
    card = compose_citation_card({
        **{k: slot[k] for k in ("source_path", "heading_path", "page_start", "page_end",
                                "block_id", "anchor_id", "anchor_kind")},
        "num": number, "linked_nums": [number], "answer_hit_num": n, "original_num": n,
        "anchor": anchor, "source_name": name, "title": name, "location_label": location,
        "is_inpaper": False, "citation_route": "system_a", "routing_reason": "local_evidence_turn",
        "evidence_source": "local_evidence_excerpt", "reader_evidence_quote": quote,
        "answer_claim": _extract_readable_evidence_sentence(hit), "evidence_quote": quote,
        "binding_status": "grounded", "binding_confidence": 1.0,
    }, locale=locale)
    # The shared card formatter can shorten prose. For a direct excerpt the
    # copy shown in the card and the one searched by the reader must agree.
    if digest := slot.get("paragraph_sha256"):
        card.update(routing_reason="local_evidence_paragraph", evidence_fingerprint=digest)
    return card_with_literal_excerpt(card, quote)


def _review_prompt(refs: dict | None, owner: int, previous: dict | None) -> str:
    prompt = str((refs or {}).get("prompt") or "").strip()
    signature = (refs or {}).get("prompt_sig")
    if signature and signature != hashlib.sha1(prompt.encode("utf-8", errors="ignore")).hexdigest()[:16]:
        return ""
    if previous and previous.get("id") == owner and previous.get("role") == "user":
        original = str(previous.get("content") or "").strip()
        if prompt and prompt != original:
            return ""
        return original
    return prompt if signature else ""


def _table_links(prompt: str, visible: list[VisibleExcerpt], bound: dict[str, dict]) -> list[dict]:
    label = table_request(prompt)
    if not label and any(h["meta"].get("local_grouped_row") for h in bound.values()):
        label = grouped_request(prompt)
    if not label and len(bound) == 1:
        meta = next(iter(bound.values()))["meta"]
        if meta.get("local_parameter_row"):
            label = requested_parameter(prompt, meta)
            if not label or label != meta["local_parameter_row"]:
                return []
    if not label and not implicit_table_query(prompt):
        return []
    prose = {}
    for item in visible:
        hit = bound[item.anchor]
        meta = hit["meta"]
        if (label and meta.get("local_table_prose") == label and not meta.get("structured_kind")
                and (key := page_key(hit)) and prose_mentions(item.text, label)
                and meta.get("citation_plan_evidence_quote") in prose_mentions(str(hit.get("text") or ""), label)):
            prose.setdefault(key, item.anchor)
    result = []
    for item in visible:
        hit = bound[item.anchor]
        meta = hit["meta"]
        row = verified_table_row(hit, str(meta.get("citation_plan_evidence_quote") or ""))
        if (not row or (label and row.label != label)
                or (meta.get("local_parameter_row") and len(bound) != 1)):
            continue
        table = {**row.display(), "anchor": item.anchor, "prose_anchor": prose.get(page_key(hit), "")}
        if meta.get("local_grouped_row"):
            group = requested_group(prompt, meta)
            if not group or group != meta.get("local_grouped_column"):
                continue
            table["column_group"] = group
        elif meta.get("local_parameter_row"):
            table["parameter_row"] = True
        result.append(table)
    return result


def review_empty_local_excerpts(rec: dict, owner: int, previous: dict | None) -> None:
    """A blocked answer never exposes a saved action, even when the cache is stale."""
    meta = rec.get("meta")
    if not isinstance(meta, dict):
        return
    meta.pop("local_evidence_review", None)
    meta.pop("local_evidence_tables", None)
    meta.pop("local_evidence_other_pages", None)
    meta.pop("local_sentence_contexts", None)
    meta.pop("local_equation_locations", None)
    quality = meta.get("answer_quality")
    if (owner > 0 and meta.get("refs_user_msg_id") == owner and meta.get("local_evidence_only") is True
            and isinstance(quality, dict) and quality.get("has_hits") is False
            and quality.get("minimum_ok") is True and not meta.get("canonical_hit_paths")):
        if review := review_visible_excerpts(_review_prompt(None, owner, previous), []):
            meta["local_evidence_review"] = review


def render_local_excerpts(
    rec: dict, refs: dict | None, message_id: int, owner: int, locale: str, previous: dict | None = None,
) -> None:
    """Revalidate the persisted candidate, slot and line together on every read."""
    from kb.agent.tools import _extract_readable_evidence_sentence

    meta = dict(rec["meta"])
    meta.pop("local_evidence_review", None)
    meta.pop("local_evidence_tables", None)
    meta.pop("local_evidence_other_pages", None)
    meta.pop("local_sentence_contexts", None)
    meta.pop("local_equation_locations", None)
    quality = meta["answer_quality"] if isinstance(meta.get("answer_quality"), dict) else {}
    plan = quality["citation_plan"] if isinstance(quality.get("citation_plan"), dict) else {}
    slots = plan.get("slots") or []
    paths = meta.get("canonical_hit_paths") or []
    hits = (refs or {}).get("hits") or []
    ready = (
        message_id > 0 and quality.get("has_hits") is True and quality.get("minimum_ok") is True
        and plan.get("source") == "local_evidence_turn" and plan.get("system_a_enabled") is True
        and plan.get("system_b_enabled") is False and owner > 0 and meta.get("refs_user_msg_id", owner) == owner
        and isinstance(hits, list) and all(isinstance(h, dict) and isinstance(h.get("meta"), dict) for h in hits)
        and isinstance(slots, list) and isinstance(paths, list) and len(slots) == len(paths) == len(hits)
    )
    expected = build_local_evidence_system_a_plan(hits)[1]["slots"] if ready else []
    prompt = _review_prompt(refs, owner, previous) if ready else ""
    owned = (
        prompt and refs and refs.get("prompt_sig") and meta.get("refs_user_msg_id") == owner
        and prompt == str(refs.get("prompt") or "").strip()
        and (not previous or previous.get("role") != "user" or previous.get("id") == owner)
    )
    answer = str(rec.get("content") or "")
    # The shared reconciler drops unbound [n] markers. Protect only literal
    # numbers in a fully verified excerpt. Keep the final application link live.
    printed = {}
    numbers, cards, lines, visible = {}, [], [], []
    bound = {}
    for position, line in enumerate(answer.splitlines()):
        marker = _BULLET_END.search(line) if line.startswith("- ") else None
        if marker:
            n = int(marker[1])
            if (n <= len(expected) and slots[n - 1] == expected[n - 1]
                    and (not expected[n - 1].get("paragraph_sha256")
                         or (owned and type(meta.get("refs_user_msg_id")) is int
                             and type(slots[n - 1]["candidate_hits"][0]) is int
                             and type(hits[n - 1]["meta"].get("ref_answer_citation_num")) is int))
                    and paths[n - 1] == expected[n - 1]["source_path"]
                    and _bound_bullet(line, n, hits[n - 1], expected[n - 1], paths[n - 1])):
                # Number papers by first appearance. Repeated papers still get
                # distinct click targets and retain the original retrieval ID.
                number = numbers.setdefault(source_path_key(paths[n - 1]), len(numbers) + 1)
                anchor = f"kb-cite-local-{message_id}-{position}-{n}"
                cards.append(_direct_card(expected[n - 1], hits[n - 1], n, number, anchor, locale))
                visible.append(VisibleExcerpt(anchor, _extract_readable_evidence_sentence(hits[n - 1]), n))
                bound[anchor] = hits[n - 1]
                prose = line[:marker.start()]
                excerpt = visible[-1].text
                if preserves_numbers(hits[n - 1]) and excerpt and prose.endswith(excerpt):
                    def protect(match):
                        token = f"KBPrinted{len(printed)}End"
                        while token in answer or token in printed:
                            token += "X"
                        printed[token] = match[0]
                        return token
                    prose = prose[:-len(excerpt)] + PRINTED.sub(protect, excerpt)
                line = f"{prose} [{number}](#{anchor})."
            else:
                line = line[:marker.start()] + "."
        lines.append(line)
    body = "\n".join(lines)
    copy = _normalize_copy_citation_links(body, cards)
    model = _build_paper_guide_render_packet_model(
        answer_markdown=answer, rendered_body=body, rendered_content=body,
        copy_markdown=copy, copy_text=_md_to_plain_text(copy), cite_details=cards,
        refs_user_msg_id=owner, locale=locale,
    )
    packet = reconcile_render_packet(_paper_guide_model_dump(model), local_answer=True)
    for token, literal in printed.items():
        for field in ("rendered_body", "rendered_content", "copy_markdown", "copy_text"):
            packet[field] = packet[field].replace(token, literal)
    anchors = {d.get("anchor") for d in packet.get("cite_details", []) if isinstance(d, dict)}
    verified = [v for v in visible if v.anchor in anchors and f"](#{v.anchor})" in packet["rendered_body"]]
    if owned and verified and (sentences := complete_sentences(meta, verified, bound, slots)):
        meta["local_sentence_contexts"] = sentences
    if owned and any(s.get("image_sha256") for s in expected):
        if locations := reader_locations(prompt, packet["rendered_body"], hits, slots, expected, paths):
            meta["local_equation_locations"] = locations
    if ready and verified:
        if review := review_visible_excerpts(prompt, verified, hits=hits):
            meta["local_evidence_review"] = review
            if (owned and sum(line.startswith("- ") for line in lines) == 4
                    and (pages := _other_pages(verified, hits, slots, expected, paths))):
                meta["local_evidence_other_pages"] = pages
        if prompt and (tables := _table_links(prompt, verified, bound)):
            meta["local_evidence_tables"] = tables
            link_table_questions(review, tables)
    meta.pop("render_cache", None)
    contracts = meta.get("paper_guide_contracts")
    meta["paper_guide_contracts"] = {**(contracts if isinstance(contracts, dict) else {}), "render_packet": packet}
    navigation = [(item, slots[item["slot"] - 1]["evidence_quote"])
                  for item in meta.get("local_evidence_other_pages", [])]
    cache_key = (packet, meta.get("local_evidence_review"), meta.get("local_evidence_tables"), navigation)
    for key in ("local_equation_locations", "local_sentence_contexts"):
        if meta.get(key):
            cache_key += (meta[key],)
    signature = hashlib.sha256(str(cache_key).encode()).hexdigest()[:12]
    rec.update(meta=meta, refs_user_msg_id=owner, render_cache_key=signature)
    project_render_packet_to_record(rec, packet)
