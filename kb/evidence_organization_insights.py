from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_CITATION_GROUP_RE = re.compile(r"(?<!\[)\[(\d+(?:\s*(?:,|-)\s*\d+)*)\](?!\])")
_MD_SUFFIX_RE = re.compile(r"(?:\.en)?\.md$", flags=re.IGNORECASE)

_QUANTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<sign>[-+]?)"
    r"(?P<num>(?:\d+(?:\.\d+)?|\.\d+))"
    r"\s*"
    r"(?P<unit>ns|μs|µs|us|ms|sec|seconds?|s|min|MHz|kHz|Hz|fps|frames/s|mm|cm|nm|μm|µm|um|TB|GB|KB)"
    r"(?![A-Za-z0-9_/])",
    flags=re.IGNORECASE,
)
_SAMPLING_RATIO_DECIMAL_RE = re.compile(
    r"(?:sampling\s+(?:rate|ratio)|sub[- ]?sampling\s+ratio|采样率|压缩率)"
    r"\s*(?:=|:|of|at|为|是)?\s*"
    r"(?P<num>0\.\d+)(?!\s*%)",
    flags=re.IGNORECASE,
)

_CONDITIONAL_CUE_RE = re.compile(
    r"\b(?:when|whereas|while|depending\s+on|in\s+contrast|"
    r"low[- ]sampling|high[- ]noise|trade[- ]?off|boundary|not\s+directly\s+comparable)\b"
    r"|(?:条件下|取决于|而在|相比之下|低采样|高噪声|权衡|适用条件|边界|不可直接比较|不同设置)",
    flags=re.IGNORECASE,
)
_DIVERGENCE_CUE_RE = re.compile(
    r"\b(?:outperforms?|surpass(?:es|ed)?|exceeds?|leads?|higher\s+than|lower\s+than|"
    r"faster\s+than|slower\s+than|conflicts?|contradicts?|disagrees?|versus|vs\.?)\b"
    r"|(?:优于|领先|超过|高于|低于|快于|慢于|分歧|冲突|相反|互有胜负|差距)",
    flags=re.IGNORECASE,
)
_CONSENSUS_CUE_RE = re.compile(
    r"\b(?:both|all\s+three|consistently|agree|shared|common|jointly|confirm|converge)\b"
    r"|(?:一致|共同|均指出|均表明|共识|都采用|同样)",
    flags=re.IGNORECASE,
)


def clean_pdf_display_name(raw: object) -> str:
    text = str(raw or "").strip().replace("\\", "/")
    if not text:
        return ""
    leaf = text.rstrip("/").rsplit("/", 1)[-1]
    if _MD_SUFFIX_RE.search(leaf):
        return _MD_SUFFIX_RE.sub(".pdf", leaf)
    return leaf


def source_match_keys(raw: object) -> set[str]:
    text = str(raw or "").strip().replace("\\", "/")
    if not text:
        return set()
    leaf = text.rstrip("/").rsplit("/", 1)[-1]
    stem = _MD_SUFFIX_RE.sub("", leaf)
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    keys = {
        text.casefold(),
        leaf.casefold(),
        f"{stem}.pdf".casefold(),
        f"{stem}.en.md".casefold(),
        f"{stem}.md".casefold(),
        stem.casefold(),
    }
    return {k for k in keys if k}


def excerpt_sha1_fingerprint(text: object) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return ""
    digest = hashlib.sha1(normalized.encode("utf-8", "ignore")).hexdigest()
    return f"sha1:{digest}"


def _fmt_num(val: float) -> str:
    if abs(val) >= 10:
        formatted = f"{val:.2f}"
    elif abs(val) >= 1:
        formatted = f"{val:.3f}"
    elif abs(val) >= 0.001:
        formatted = f"{val:.4f}"
    else:
        formatted = f"{val:.3g}"
    if "." in formatted and "e" not in formatted.lower():
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted


def extract_cell_unit_conversions(text: object, *, limit: int = 4) -> list[dict[str, str]]:
    """Derive deterministic canonical-unit reference values while keeping raw text untouched."""
    surface = str(text or "").strip()
    if not surface:
        return []
    results: list[dict[str, str]] = []
    seen_raw: set[str] = set()

    for match in _QUANTITY_RE.finditer(surface):
        raw_token = match.group(0).strip()
        sign = match.group("sign") or ""
        try:
            value = float(f"{sign}{match.group('num')}")
        except ValueError:
            continue
        unit_raw = match.group("unit")
        unit_low = unit_raw.lower()

        canonical = ""
        dimension = ""
        # Prevent matching standalone "s" when preceded by plural/word boundary noise or negative numbers inapplicable to physical units
        if unit_low in {"s", "sec", "second", "seconds"}:
            if value <= 0 or value > 3600:
                continue
            canonical = f"{_fmt_num(value * 1000.0)} ms"
            dimension = "time"
        elif unit_low in {"μs", "µs", "us"}:
            canonical = f"{_fmt_num(value / 1000.0)} ms"
            dimension = "time"
        elif unit_low == "ns":
            canonical = f"{_fmt_num(value / 1_000_000.0)} ms"
            dimension = "time"
        elif unit_low == "min":
            if value <= 0 or value > 600:
                continue
            canonical = f"{_fmt_num(value * 60_000.0)} ms"
            dimension = "time"
        elif unit_low == "khz":
            hz = value * 1000.0
            period_ms = (1000.0 / hz) if hz > 0 else 0.0
            canonical = f"{_fmt_num(hz)} Hz" + (f" ({_fmt_num(period_ms)} ms)" if period_ms > 0 else "")
            dimension = "frequency"
        elif unit_low == "mhz":
            hz = value * 1_000_000.0
            canonical = f"{_fmt_num(hz)} Hz"
            dimension = "frequency"
        elif unit_low in {"fps", "frames/s"}:
            if value > 0:
                canonical = f"{_fmt_num(value)} Hz ({_fmt_num(1000.0 / value)} ms/frame)"
                dimension = "frame_rate"
        elif unit_low == "hz":
            if value > 0:
                canonical = f"{_fmt_num(1000.0 / value)} ms/cycle"
                dimension = "frequency"
        elif unit_low == "nm":
            canonical = f"{_fmt_num(value / 1000.0)} μm"
            dimension = "length"
        elif unit_low == "mm":
            canonical = f"{_fmt_num(value * 1000.0)} μm"
            dimension = "length"
        elif unit_low == "cm":
            canonical = f"{_fmt_num(value * 10_000.0)} μm"
            dimension = "length"
        elif unit_low == "um":
            canonical = f"{_fmt_num(value)} μm"
            dimension = "length"
        elif unit_low == "gb":
            canonical = f"{_fmt_num(value * 1024.0)} MB"
            dimension = "storage"
        elif unit_low == "tb":
            canonical = f"{_fmt_num(value * 1024.0 * 1024.0)} MB"
            dimension = "storage"
        elif unit_low == "kb":
            canonical = f"{_fmt_num(value / 1024.0)} MB"
            dimension = "storage"

        key = raw_token.casefold()
        if canonical and key not in seen_raw:
            seen_raw.add(key)
            results.append(
                {
                    "raw": raw_token,
                    "canonical": canonical,
                    "dimension": dimension,
                }
            )
            if len(results) >= limit:
                return results

    for match in _SAMPLING_RATIO_DECIMAL_RE.finditer(surface):
        raw_num = match.group("num")
        try:
            ratio = float(raw_num)
        except ValueError:
            continue
        if 0.0 < ratio < 1.0 and raw_num not in seen_raw:
            seen_raw.add(raw_num)
            results.append(
                {
                    "raw": raw_num,
                    "canonical": f"{_fmt_num(ratio * 100.0)}%",
                    "dimension": "ratio",
                }
            )
            if len(results) >= limit:
                break

    return results


def annotate_evidence_matrix_record(record: dict[str, Any]) -> dict[str, Any]:
    """Attach non-destructive top-level `unit_conversions_by_row` and `evidence_sha1_by_id` maps without altering `rows`/`evidence` fingerprints."""
    if not isinstance(record, dict):
        return record
    out = dict(record)
    evidence_list = [item for item in list(out.get("evidence") or []) if isinstance(item, dict)]
    evidence_by_id: dict[str, dict[str, Any]] = {}
    evidence_sha1_by_id: dict[str, str] = {}
    for ev in evidence_list:
        ev_id = str(ev.get("id") or "").strip()
        ev_quote = str(ev.get("evidence_quote") or "").strip()
        if ev_id:
            evidence_by_id[ev_id] = ev
            if ev_quote:
                evidence_sha1_by_id[ev_id] = excerpt_sha1_fingerprint(ev_quote)

    unit_conversions_by_row: dict[str, dict[str, list[dict[str, str]]]] = {}
    for idx, row in enumerate(list(out.get("rows") or [])):
        if not isinstance(row, dict):
            continue
        row_id = str(row.get("id") or f"row-{idx + 1}").strip()
        cells = row.get("cells")
        if not isinstance(cells, dict):
            continue
        row_map: dict[str, list[dict[str, str]]] = {}
        for field, cell in cells.items():
            if not isinstance(cell, dict):
                continue
            val = str(cell.get("value") or "").strip()
            conversions = extract_cell_unit_conversions(val)
            if not conversions:
                for ev_id in list(cell.get("evidence_ids") or [])[:1]:
                    ev = evidence_by_id.get(str(ev_id or "").strip())
                    if ev:
                        conversions = extract_cell_unit_conversions(ev.get("evidence_quote"))
                        if conversions:
                            break
            if conversions:
                row_map[str(field)] = conversions
        if row_map:
            unit_conversions_by_row[row_id] = row_map

    out["unit_conversions_by_row"] = unit_conversions_by_row
    out["evidence_sha1_by_id"] = evidence_sha1_by_id
    return out


def row_audit_metadata_summary(row: dict[str, Any], evidence_by_id: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Summarize pages, headings, excerpt SHA-1 hashes, and canonical unit conversions for CSV export."""
    pages: list[int] = []
    headings: list[str] = []
    hashes: list[str] = []
    conversions: list[str] = []
    cells = row.get("cells") if isinstance(row.get("cells"), dict) else {}
    for field, cell in cells.items():
        if not isinstance(cell, dict):
            continue
        for conv in list(cell.get("unit_conversions") or extract_cell_unit_conversions(cell.get("value"))):
            if isinstance(conv, dict) and conv.get("raw") and conv.get("canonical"):
                entry = f"{field}: {conv['raw']} -> {conv['canonical']}"
                if entry not in conversions:
                    conversions.append(entry)
        for ev_id in list(cell.get("evidence_ids") or []):
            ev = evidence_by_id.get(str(ev_id or "").strip())
            if not isinstance(ev, dict):
                continue
            p = int(ev.get("page_start") or 0)
            if p > 0 and p not in pages:
                pages.append(p)
            h = str(ev.get("heading_path") or ev.get("location_label") or "").strip()
            if h and h not in headings:
                headings.append(h)
            digest = str(ev.get("excerpt_sha1") or excerpt_sha1_fingerprint(ev.get("evidence_quote")))
            if digest:
                labeled = f"{field}={digest}"
                if labeled not in hashes:
                    hashes.append(labeled)
    pages.sort()
    return {
        "source_pdf": clean_pdf_display_name(row.get("source_path") or row.get("paper") or row.get("source_name")),
        "evidence_pages": ", ".join(f"p.{p}" for p in pages),
        "evidence_headings": " | ".join(headings[:5]),
        "evidence_excerpt_sha1": "; ".join(hashes),
        "unit_conversions_ref": "; ".join(conversions),
    }


def evidence_matrix_audit_json(record: dict[str, Any]) -> bytes:
    """Export an auditable JSON verification package with PDF basenames, page locators, and SHA-1 excerpt hashes."""
    annotated = annotate_evidence_matrix_record(record)
    evidence_by_id = {
        str(item.get("id") or ""): item
        for item in list(annotated.get("evidence") or [])
        if isinstance(item, dict) and str(item.get("id") or "")
    }
    unit_by_row = annotated.get("unit_conversions_by_row") if isinstance(annotated.get("unit_conversions_by_row"), dict) else {}
    audited_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(list(annotated.get("rows") or [])):
        if not isinstance(row, dict):
            continue
        row_id = str(row.get("id") or f"row-{idx + 1}").strip()
        row_units = unit_by_row.get(row_id) if isinstance(unit_by_row.get(row_id), dict) else {}
        source_pdf = clean_pdf_display_name(row.get("source_path") or row.get("paper") or row.get("source_name"))
        cells_out: dict[str, Any] = {}
        raw_cells = row.get("cells") if isinstance(row.get("cells"), dict) else {}
        for field, cell in raw_cells.items():
            if not isinstance(cell, dict):
                continue
            cell_evidence: list[dict[str, Any]] = []
            for ev_id in list(cell.get("evidence_ids") or []):
                ev = evidence_by_id.get(str(ev_id or "").strip())
                if not isinstance(ev, dict):
                    continue
                quote = str(ev.get("evidence_quote") or "")
                cell_evidence.append(
                    {
                        "id": str(ev.get("id") or ""),
                        "source_pdf": clean_pdf_display_name(ev.get("source_path") or ev.get("source_name")) or source_pdf,
                        "source_path": str(ev.get("source_path") or ""),
                        "page_start": ev.get("page_start"),
                        "page_end": ev.get("page_end") or ev.get("page_start"),
                        "heading_path": str(ev.get("heading_path") or ev.get("location_label") or ""),
                        "verbatim_excerpt": quote,
                        "excerpt_sha1": str(ev.get("excerpt_sha1") or excerpt_sha1_fingerprint(quote)),
                    }
                )
            cells_out[str(field)] = {
                "value": str(cell.get("value") or ""),
                "support_status": str(cell.get("support_status") or "missing"),
                "manual_override": bool(cell.get("manual_override")),
                "unit_conversions": list(row_units.get(str(field)) or extract_cell_unit_conversions(cell.get("value"))),
                "evidence": cell_evidence,
            }
        audited_rows.append(
            {
                "row_id": str(row.get("id") or ""),
                "paper": str(row.get("paper") or row.get("source_name") or ""),
                "source_pdf": source_pdf,
                "source_path": str(row.get("source_path") or ""),
                "year": str(row.get("year") or ""),
                "notes": str(row.get("notes") or ""),
                "cells": cells_out,
            }
        )
    payload = {
        "schema": "pi_zaya.evidence_matrix_audit.v1",
        "matrix_id": str(annotated.get("id") or ""),
        "title": str(annotated.get("title") or "Evidence matrix"),
        "objective": str(annotated.get("objective") or ""),
        "revision": int(annotated.get("revision") or 1),
        "quality_status": str(annotated.get("quality_status") or "draft"),
        "rows": audited_rows,
        "comparison_audits": list(annotated.get("comparison_audits") or []),
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _extract_citation_nums(text: str) -> list[int]:
    nums: list[int] = []
    seen: set[int] = set()
    for m in _CITATION_GROUP_RE.finditer(str(text or "")):
        for part in re.split(r"\s*,\s*", m.group(1)):
            part = part.strip()
            if "-" in part:
                a_str, b_str = [x.strip() for x in part.split("-", 1)]
                if a_str.isdigit() and b_str.isdigit():
                    a, b = int(a_str), int(b_str)
                    if 0 < a <= b and b - a <= 12:
                        for n in range(a, b + 1):
                            if n not in seen:
                                seen.add(n)
                                nums.append(n)
            elif part.isdigit():
                n = int(part)
                if n > 0 and n not in seen:
                    seen.add(n)
                    nums.append(n)
    return nums


def build_research_brief_stance_summary(
    record: dict[str, Any],
    *,
    source_matrix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Group source-backed brief claims and matrix audits into Consensus, Conditional Differences, and Direct Divergences."""
    evidence_items = [item for item in list(record.get("evidence") or []) if isinstance(item, dict)]
    ev_by_num: dict[int, dict[str, Any]] = {}
    ev_by_source_key: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, ev in enumerate(evidence_items):
        cnum = int(ev.get("citation_number") or (idx + 1))
        if cnum not in ev_by_num:
            ev_by_num[cnum] = {**ev, "_evidence_index": idx}
        for sk in source_match_keys(ev.get("source_path") or ev.get("source_name")):
            if sk not in ev_by_source_key:
                ev_by_source_key[sk] = (cnum, {**ev, "_evidence_index": idx})

    def _source_refs_for_nums(nums: list[int]) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for n in nums:
            ev = ev_by_num.get(n)
            if not ev:
                continue
            refs.append(
                {
                    "citation_number": n,
                    "source_pdf": clean_pdf_display_name(ev.get("source_path") or ev.get("source_name")),
                    "source_path": str(ev.get("source_path") or ""),
                    "page_start": ev.get("page_start"),
                    "heading_path": str(ev.get("heading_path") or ev.get("location_label") or ""),
                    "evidence_index": int(ev.get("_evidence_index", 0)),
                }
            )
        return refs

    consensus: list[dict[str, Any]] = []
    conditional: list[dict[str, Any]] = []
    divergences: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    # 1. Deterministic comparison audits from linked Evidence Matrix (highest fidelity)
    if isinstance(source_matrix, dict):
        for audit in list(source_matrix.get("comparison_audits") or []):
            if not isinstance(audit, dict):
                continue
            status = str(audit.get("status") or "").strip().lower()
            mode = str(audit.get("mode") or "ranking").strip().lower()
            conclusion = str(audit.get("conclusion") or "").strip()
            if not conclusion:
                continue
            sig = conclusion.casefold()
            if sig in seen_texts:
                continue
            seen_texts.add(sig)
            cite_nums: list[int] = []
            for side_name in (audit.get("left_source_name"), audit.get("right_source_name")):
                for sk in source_match_keys(side_name):
                    hit = ev_by_source_key.get(sk)
                    if hit and hit[0] not in cite_nums:
                        cite_nums.append(hit[0])
                        break
            item_payload = {
                "text": conclusion,
                "citation_numbers": cite_nums,
                "sources": _source_refs_for_nums(cite_nums),
                "origin": "matrix_audit",
                "metric": str(audit.get("metric") or ""),
                "boundaries": [str(r) for r in list(audit.get("reasons") or []) if str(r).strip()],
            }
            if status == "not_comparable":
                conditional.append(item_payload)
            elif mode == "replication" and str(audit.get("relation") or "").lower() in {"equal", "equivalent", "consistent"}:
                consensus.append(item_payload)
            else:
                divergences.append(item_payload)

    # 2. Cited claims from brief content_markdown
    content = str(record.get("content_markdown") or "")
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("| ---"):
            continue
        cleaned_line = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", line).strip()
        # Split long paragraphs into cited sentences while keeping bullets whole if single-claim
        segments = (
            [s.strip() for s in re.split(r"(?<=[。！？.!?])\s*", cleaned_line) if s.strip()]
            if len(cleaned_line) > 180
            else [cleaned_line]
        )
        for seg in segments:
            nums = _extract_citation_nums(seg)
            if not nums:
                continue
            plain = re.sub(r"\s+", " ", _CITATION_GROUP_RE.sub("", seg)).strip(" ；;。")
            if len(plain) < 14:
                continue
            sig = plain.casefold()
            if sig in seen_texts:
                continue
            seen_texts.add(sig)
            distinct_pdfs = {
                r["source_pdf"].casefold()
                for r in _source_refs_for_nums(nums)
                if r.get("source_pdf")
            }
            entry = {
                "text": seg.strip(),
                "citation_numbers": nums,
                "sources": _source_refs_for_nums(nums),
                "origin": "brief_claim",
            }
            has_cond = bool(_CONDITIONAL_CUE_RE.search(plain))
            has_div = bool(_DIVERGENCE_CUE_RE.search(plain))
            has_cons = bool(_CONSENSUS_CUE_RE.search(plain))

            if has_div and not has_cond:
                divergences.append(entry)
            elif has_cond:
                conditional.append(entry)
            elif len(distinct_pdfs) >= 2 or len(nums) >= 2 or has_cons:
                consensus.append(entry)
            elif len(consensus) < 3 and not has_div:
                # Single-source grounded finding when multi-citation lines are scarce
                conditional.append(entry)

    return {
        "consensus": consensus[:10],
        "conditional_differences": conditional[:10],
        "direct_divergences": divergences[:10],
        "total_grouped": len(consensus[:10]) + len(conditional[:10]) + len(divergences[:10]),
    }


def collect_paper_backlinks(chat_store: Any, *, source_path: str) -> dict[str, Any]:
    """Find all Research Notes and Evidence Matrices citing `source_path` with page & section locators."""
    target_keys = source_match_keys(source_path)
    if not target_keys:
        return {
            "source_path": "",
            "source_pdf": "",
            "total_count": 0,
            "notes": [],
            "matrices": [],
        }

    note_hits: list[dict[str, Any]] = []
    seen_notes: set[str] = set()
    try:
        candidate_notes = list(chat_store.list_research_notes_for_source_paths(sorted(target_keys), limit=200) or [])
    except Exception:
        candidate_notes = []

    for summary in candidate_notes:
        note_id = str(summary.get("id") or "").strip()
        if not note_id or note_id in seen_notes:
            continue
        full_note = chat_store.get_research_note(note_id) or summary
        source_state = full_note.get("source_state") if isinstance(full_note.get("source_state"), dict) else {}
        links = [lnk for lnk in list(source_state.get("links") or []) if isinstance(lnk, dict)]
        matched_anchors: list[dict[str, Any]] = []
        for lnk in links:
            lnk_keys = source_match_keys(lnk.get("source_path") or lnk.get("source_name"))
            if not (lnk_keys & target_keys):
                continue
            quote = str(
                lnk.get("evidence_quote")
                or lnk.get("text")
                or ((lnk.get("target") or {}).get("text") if isinstance(lnk.get("target"), dict) else "")
                or ""
            ).strip()
            page_start = lnk.get("page_start") or (
                (lnk.get("target") or {}).get("page_start") if isinstance(lnk.get("target"), dict) else None
            )
            heading = str(
                lnk.get("heading_path")
                or ((lnk.get("target") or {}).get("heading_path") if isinstance(lnk.get("target"), dict) else "")
                or ""
            ).strip()
            matched_anchors.append(
                {
                    "page_start": int(page_start) if isinstance(page_start, int) and page_start > 0 else None,
                    "heading_path": heading,
                    "block_id": str(lnk.get("block_id") or "").strip(),
                    "anchor_id": str(lnk.get("anchor_id") or "").strip(),
                    "snippet": quote[:260],
                }
            )
        if not matched_anchors:
            content_preview = str(full_note.get("content_markdown") or "").strip()[:240]
            matched_anchors.append(
                {
                    "page_start": None,
                    "heading_path": "",
                    "block_id": "",
                    "anchor_id": "",
                    "snippet": content_preview,
                }
            )
        seen_notes.add(note_id)
        pages = sorted({a["page_start"] for a in matched_anchors if isinstance(a.get("page_start"), int)})
        note_hits.append(
            {
                "note_id": note_id,
                "project_id": full_note.get("project_id"),
                "title": str(full_note.get("title") or "Untitled note"),
                "tags": list(full_note.get("tags") or []),
                "pages": pages,
                "anchors": matched_anchors[:6],
                "updated_at": full_note.get("updated_at"),
            }
        )

    matrix_hits: list[dict[str, Any]] = []
    try:
        projects = list(chat_store.list_projects() or [])
    except Exception:
        projects = []
    for proj in projects:
        proj_id = str(proj.get("id") or "").strip()
        if not proj_id:
            continue
        try:
            summaries = list(chat_store.list_evidence_matrices(proj_id, limit=60) or [])
        except Exception:
            continue
        for m_sum in summaries:
            m_id = str(m_sum.get("id") or "").strip()
            if not m_id:
                continue
            record = chat_store.get_evidence_matrix(m_id)
            if not isinstance(record, dict):
                continue
            matched_cells: list[dict[str, Any]] = []
            pages_set: set[int] = set()
            for ev in list(record.get("evidence") or []):
                if not isinstance(ev, dict):
                    continue
                ev_keys = source_match_keys(ev.get("source_path") or ev.get("source_name"))
                if not (ev_keys & target_keys):
                    continue
                p = int(ev.get("page_start") or 0)
                if p > 0:
                    pages_set.add(p)
                matched_cells.append(
                    {
                        "field": str(ev.get("field") or ""),
                        "page_start": p if p > 0 else None,
                        "heading_path": str(ev.get("heading_path") or ev.get("location_label") or ""),
                        "block_id": str(ev.get("block_id") or ""),
                        "anchor_id": str(ev.get("anchor_id") or ""),
                        "snippet": str(ev.get("evidence_quote") or "")[:260],
                    }
                )
            if not matched_cells:
                for row in list(record.get("rows") or []):
                    if not isinstance(row, dict):
                        continue
                    row_keys = source_match_keys(row.get("source_path") or row.get("paper") or row.get("source_name"))
                    if row_keys & target_keys:
                        matched_cells.append(
                            {
                                "field": "row",
                                "page_start": None,
                                "heading_path": "",
                                "block_id": "",
                                "anchor_id": "",
                                "snippet": str(row.get("notes") or "")[:240],
                            }
                        )
                        break
            if matched_cells:
                matrix_hits.append(
                    {
                        "matrix_id": m_id,
                        "project_id": proj_id,
                        "project_name": str(proj.get("name") or ""),
                        "title": str(record.get("title") or "Evidence matrix"),
                        "quality_status": str(record.get("quality_status") or "draft"),
                        "pages": sorted(pages_set),
                        "anchors": matched_cells[:6],
                        "updated_at": record.get("updated_at"),
                    }
                )

    return {
        "source_path": str(source_path or ""),
        "source_pdf": clean_pdf_display_name(source_path),
        "total_count": len(note_hits) + len(matrix_hits),
        "notes": note_hits,
        "matrices": matrix_hits,
    }
