from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from kb import task_runtime
from kb.evidence_text import (
    clean_display_text as _clean_evidence_display_text,
    evidence_sentence_quality as _evidence_sentence_quality,
    looks_low_value_citation_context as _looks_low_value_citation_context,
    pick_readable_evidence_text as _pick_readable_evidence_text,
)
from kb.markdown_rendering import _md_to_plain_text


_STRUCT_CITE_RE = re.compile(r"\[\[\s*CITE\s*:\s*([A-Za-z0-9_-]{4,24})\s*:\s*(\d{1,4})\s*\]\]", re.IGNORECASE)
_STRUCT_CITE_SINGLE_RE = re.compile(r"(?<!\[)\[\s*CITE\s*:\s*([A-Za-z0-9_-]{4,24})(?:\s*:\s*(\d{1,4}))?\s*\](?!\])", re.IGNORECASE)
_STRUCT_CITE_SID_ONLY_RE = re.compile(r"\[\[\s*CITE\s*:\s*([A-Za-z0-9_-]{4,24})\s*\]\]", re.IGNORECASE)
_STRUCT_CITE_GARBAGE_RE = re.compile(r"\[\[?\s*CITE\s*:[^\]\n]*\]?\]", re.IGNORECASE)
_STRUCT_CITE_ATOM_PATTERN = (
    r"(?:"
    r"\[\[\s*CITE\s*:\s*[A-Za-z0-9_-]{4,24}(?:\s*:\s*\d{1,4})?\s*\]\]"
    r"|\[\s*CITE\s*:\s*[A-Za-z0-9_-]{4,24}(?:\s*:\s*\d{1,4})?\s*\]"
    r")"
)
_WRAPPED_STRUCT_CITE_RE = re.compile(
    r"(?<!\[)(?:\[\s*){0,3}"
    + _STRUCT_CITE_ATOM_PATTERN
    + r"(?:\s*\]){0,3}(?!\])",
    re.IGNORECASE,
)
_STRUCT_SUPPORT_RE = re.compile(r"\[\[\s*SUPPORT\s*:[^\]\n]+\]\]", re.IGNORECASE)
_STRUCT_SID_INLINE_RE = re.compile(r"\[\s*SID\s*:\s*[A-Za-z0-9_-]{4,24}\s*\]", re.IGNORECASE)
_STRUCT_SID_HEADER_LINE_RE = re.compile(
    r"(?im)^\s*\[\d{1,3}\]\s*\[\s*SID\s*:\s*[A-Za-z0-9_-]{4,24}\s*\][^\n]*\n?",
    re.IGNORECASE,
)
_VISIBLE_NUMERIC_CITE_RE = re.compile(r"\[\d{1,4}(?:\s*(?:-|–|—|,)\s*\d{1,4})*\]")
_LINKED_NUMERIC_CITE_RE = re.compile(
    r"(?<![!\\])\[\d{1,4}(?:\s*(?:-|–|—|,)\s*\d{1,4})*\]"
    r"\(\#[^\s)]+(?:\s+\"[^\"\r\n]*\")?\)"
)
_CONFIRMED_CITATION_LINK_RE = re.compile(
    r"(?<![!\\])\[(\d{1,4})\]"
    r"\(\#((?:kb-)?cite-[^\s)]+)(?:\s+\"[^\"\r\n]*\")?\)",
    re.IGNORECASE,
)
_SINGLE_NUMERIC_CITE_RE = re.compile(r"(?<!\[)\[(\d{1,4})\](?![\]\(])")
_DOUBLE_NUMERIC_CITE_RE = re.compile(
    r"(?<![!\\])\[\[\s*(\d{1,5}(?:\s*(?:-|–|—|,|;|；|、)\s*\d{1,5})*)\s*\]\]"
)
_RETRIEVAL_ABSENCE_CLAIM_RE = re.compile(
    r"(?:"
    r"(?:当前|本次)?检索.{0,36}(?:未|没有|不包含|未提供|无法提供)|"
    r"(?:\u672a|\u6ca1\u6709|\u65e0\u6cd5).{0,36}(?:\u68c0\u7d22\u7ed3\u679c|\u68c0\u7d22\u7247\u6bb5|\u68c0\u7d22\u4e0a\u4e0b\u6587)|"
    r"(?:\u68c0\u7d22\u7ed3\u679c|\u68c0\u7d22\u7247\u6bb5|\u68c0\u7d22\u4e0a\u4e0b\u6587).{0,36}(?:\u672a|\u6ca1\u6709|\u4e0d\u5305\u542b|\u4ec5\u5305\u542b|\u53ea\u5305\u542b|\u65e0\u6cd5)|"
    r"\b(?:not|never)\b.{0,48}\b(?:retrieved|retrieval\s+results?|retrieved\s+context)\b|"
    r"\b(?:retrieval\s+results?|retrieved\s+context)\b.{0,48}\b(?:not|missing|absent|only)\b"
    r")",
    re.IGNORECASE,
)
_EQ_SOURCE_NOTE_RE = re.compile(
    r"\*\s*.*?\((\d{1,4})\).*?`([^`]+)`.*?(?:Open/Page)?[^\n]*\*",
    re.IGNORECASE,
)


def _call_with_optional_render_locale(func, *args, render_locale: str = "", **kwargs):
    call_kwargs = dict(kwargs)
    locale = str(render_locale or "").strip()
    if locale:
        try:
            params = inspect.signature(func).parameters
            accepts_locale = "render_locale" in params or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
        except (TypeError, ValueError):
            accepts_locale = True
        if accepts_locale:
            call_kwargs["render_locale"] = locale
    return func(*args, **call_kwargs)
_REF_MAP_CACHE: dict[str, dict[int, str]] = {}
# Bump whenever citation rendering/card contracts change in a way that should
# repair historical conversations on the next page load.
_RENDER_CACHE_SCHEMA_VERSION = 164


def _reading_claim_is_retrieval_notice(value: str) -> bool:
    """Return true for retrieval-state disclosures, not scientific claims."""

    plain = _md_to_plain_text(str(value or ""))
    plain = re.sub(r"\s+", " ", plain).strip()
    return bool(plain and _RETRIEVAL_ABSENCE_CLAIM_RE.search(plain))


def _env_flag(name: str, default: str = "0") -> bool:
    raw = str(os.environ.get(str(name or "").strip(), default) or "").strip()
    if not raw:
        return False
    if raw.lower() in {"1", "true", "yes", "on"}:
        return True
    try:
        return bool(int(raw))
    except Exception:
        return False


def _extract_box_number_for_display(seg: dict) -> int:
    try:
        box_num = int((seg or {}).get("support_slot_box_number") or 0)
    except Exception:
        box_num = 0
    if box_num > 0:
        return box_num
    heading = str((seg or {}).get("primary_heading_path") or "").strip()
    m = re.search(r"(?i)\bbox\s*(\d+)\b", heading)
    if m:
        try:
            return int(m.group(1) or 0)
        except Exception:
            return 0
    text = str((seg or {}).get("text") or "").strip()
    m = re.search(r"(?i)^\s*from\s+box\s*(\d+)\b", text)
    if m:
        try:
            return int(m.group(1) or 0)
        except Exception:
            return 0
    return 0


def _propagate_box_scope_for_display(segments: list[dict]) -> list[dict]:
    out = [dict(seg) if isinstance(seg, dict) else seg for seg in list(segments or [])]
    visible_direct_indices = [
        idx
        for idx, seg in enumerate(out)
        if isinstance(seg, dict)
        and str(seg.get("evidence_mode") or "").strip().lower() == "direct"
        and str(seg.get("locate_policy") or "").strip().lower() != "hidden"
    ]
    if not visible_direct_indices:
        return out
    explicit_boxes: dict[int, int] = {}
    for idx in visible_direct_indices:
        seg = out[idx]
        box_num = _extract_box_number_for_display(seg)
        if box_num <= 0:
            continue
        explicit_boxes[idx] = box_num
        seg["primary_heading_path"] = f"Box {int(box_num)}"
        seg["support_slot_box_number"] = int(box_num)
    if not explicit_boxes:
        return out
    for pos, idx in enumerate(visible_direct_indices):
        if idx in explicit_boxes:
            continue
        seg = out[idx]
        heading = str(seg.get("primary_heading_path") or "").strip()
        if re.search(r"(?i)\bfig(?:ure)?\b", heading):
            continue
        prev_box = 0
        next_box = 0
        for prev_idx in reversed(visible_direct_indices[:pos]):
            prev_box = int(explicit_boxes.get(prev_idx) or 0)
            if prev_box > 0:
                break
        for next_idx in visible_direct_indices[pos + 1 :]:
            next_box = int(explicit_boxes.get(next_idx) or 0)
            if next_box > 0:
                break
        if prev_box > 0 and prev_box == next_box:
            seg["primary_heading_path"] = f"Box {int(prev_box)}"
            seg["support_slot_box_number"] = int(prev_box)
    return out


def _render_primary_source_identity(raw: dict | None) -> str:
    if not isinstance(raw, dict):
        return ""
    # The same local paper can have a storage filename and a richer metadata
    # display name. Canonical paths are stable across those presentation forms.
    for key in ("source_path", "sourcePath", "source_name", "sourceName"):
        text = str(raw.get(key) or "").strip().lower()
        if not text:
            continue
        name = Path(text).name or text
        for suffix in (".en.md", ".md", ".pdf"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        return " ".join(name.replace("_", " ").replace("-", " ").split())
    return ""


def _render_primary_heading_identity(raw: dict | None) -> str:
    if not isinstance(raw, dict):
        return ""
    return str(raw.get("heading_path") or raw.get("headingPath") or "").strip().lower()


def _render_primary_heading_leaf_identity(raw: dict | None) -> str:
    heading = _render_primary_heading_identity(raw)
    return heading.rsplit(" / ", 1)[-1].strip() if heading else ""


def _primary_evidence_is_compatible(base: dict | None, candidate: dict | None) -> bool:
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        return False
    base_source = _render_primary_source_identity(base)
    cand_source = _render_primary_source_identity(candidate)
    if base_source and cand_source and base_source != cand_source:
        return False
    base_heading = _render_primary_heading_identity(base)
    cand_heading = _render_primary_heading_identity(candidate)
    if base_heading and cand_heading and base_heading != cand_heading:
        return False
    return True


def _primary_evidence_precision_score(raw: dict | None) -> tuple[int, int, int, int, int, int]:
    if not isinstance(raw, dict) or not raw:
        return (0, 0, 0, 0, 0, 0)
    reason = str(raw.get("selection_reason") or raw.get("selectionReason") or "").strip().lower()
    reason_rank = {
        "answer_aligned_block": 7,
        "prompt_aligned": 6,
        "reader_open": 5,
        "strict_locate": 5,
        "provenance_segment": 5,
        "shared_refs_pack": 5,
        "pending_section_seed": 2,
        "shared_contract_seed": 1,
        "answer_hit_top": 0,
    }.get(reason, 3 if reason else 0)
    strict_locate = raw.get("strict_locate")
    if strict_locate is None:
        strict_locate = raw.get("strictLocate")
    return (
        reason_rank,
        1 if str(raw.get("block_id") or raw.get("blockId") or "").strip() else 0,
        1 if str(raw.get("anchor_id") or raw.get("anchorId") or "").strip() else 0,
        1 if _render_primary_heading_identity(raw) else 0,
        1 if bool(strict_locate) else 0,
        1 if str(raw.get("source_path") or raw.get("sourcePath") or raw.get("source_name") or raw.get("sourceName") or "").strip() else 0,
    )


def _should_adopt_refs_primary(contract_primary: dict | None, refs_primary: dict | None) -> bool:
    if not isinstance(refs_primary, dict) or not refs_primary:
        return False
    if not isinstance(contract_primary, dict) or not contract_primary:
        return True
    current_score = _primary_evidence_precision_score(contract_primary)
    refs_score = _primary_evidence_precision_score(refs_primary)
    if refs_score <= current_score:
        return False
    current_reason = str(contract_primary.get("selection_reason") or contract_primary.get("selectionReason") or "").strip().lower()
    if current_reason in {"answer_hit_top", "shared_contract_seed", "pending_section_seed"}:
        return True
    if not _primary_evidence_is_compatible(contract_primary, refs_primary):
        return True
    return refs_score > current_score


def _merge_render_packet_primary_evidence(
    *,
    contract_primary: dict | None,
    provenance_primary: dict | None,
    existing_primary: dict | None,
) -> dict:
    base = dict(contract_primary or {}) if isinstance(contract_primary, dict) and contract_primary else {}
    if not base:
        if isinstance(provenance_primary, dict) and provenance_primary:
            base = dict(provenance_primary)
        elif isinstance(existing_primary, dict) and existing_primary:
            base = dict(existing_primary)
    for candidate in (provenance_primary, existing_primary):
        if not isinstance(candidate, dict) or not candidate:
            continue
        if not base:
            base = dict(candidate)
            continue
        if not _primary_evidence_is_compatible(base, candidate):
            continue
        for key, value in dict(candidate).items():
            if base.get(key) in (None, "", [], {}):
                base[key] = value
    return base


def _primary_evidence_text(raw: dict | None) -> str:
    if not isinstance(raw, dict):
        return ""
    return str(
        raw.get("highlight_snippet")
        or raw.get("highlightSnippet")
        or raw.get("snippet")
        or ""
    ).strip()


_REF_PRIMARY_LOW_VALUE_RE = re.compile(
    r"(?i)(?:"
    r"no\s+summary\s+available|metadata\s+only|only\s+metadata|"
    r"source\s+excerpt\s+says\s*[:：].*(?:\.\.\.|\u2026)|"
    r"\u539f\u6587\u7247\u6bb5\u5199\u5230\s*[:：].*(?:\.\.\.|\u2026)|"
    r"\u8fd9\u7bc7\u6587\u732e\u5f53\u524d\u7f3a\u5c11\u53ef\u7528\u6458\u8981|"
    r"\u4ec5\u6839\u636e\u5143\u6570\u636e|"
    r"\u5f53\u524d\u4ec5\u68c0\u7d22\u5230\u6587\u732e\u5143\u6570\u636e"
    r")"
)


def _primary_evidence_candidates_from_ref_hit(hit: dict | None) -> list[dict]:
    if not isinstance(hit, dict):
        return []
    ui_meta = hit.get("ui_meta") if isinstance(hit.get("ui_meta"), dict) else {}
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    reader_open = ui_meta.get("reader_open") if isinstance(ui_meta.get("reader_open"), dict) else {}
    out: list[dict] = []
    seen: set[str] = set()

    def push(raw: object, *, rank: int) -> None:
        if not isinstance(raw, dict):
            return
        text = _primary_evidence_text(raw)
        if not text:
            return
        key = re.sub(r"\s+", " ", f"{raw.get('heading_path') or raw.get('headingPath') or ''}|{text}").strip().lower()
        if key in seen:
            return
        seen.add(key)
        item = dict(raw)
        item["_rank"] = int(rank)
        out.append(item)

    push(ui_meta.get("primary_evidence"), rank=0)
    for key in ("primaryEvidence", "primary_evidence", "locateTarget", "locate_target"):
        push(reader_open.get(key), rank=1)
    if _primary_evidence_text(reader_open):
        push(reader_open, rank=2)
    for container, base_rank in ((reader_open, 3), (ui_meta, 10)):
        if not isinstance(container, dict):
            continue
        for list_key in ("evidenceAlternatives", "visibleAlternatives", "alternatives"):
            values = container.get(list_key)
            if not isinstance(values, list):
                continue
            for idx, item in enumerate(values[:8]):
                push(item, rank=base_rank + idx)
    hit_text = str(hit.get("text") or "").strip()
    if hit_text:
        push(
            {
                "heading_path": (
                    str(meta.get("heading_path") or "").strip()
                    or str(meta.get("ref_best_heading_path") or "").strip()
                    or str(ui_meta.get("heading_path") or "").strip()
                    or str(ui_meta.get("primary_evidence_heading_path") or "").strip()
                ),
                "snippet": hit_text,
                "block_id": str(meta.get("primary_block_id") or meta.get("block_id") or "").strip(),
                "anchor_id": str(meta.get("primary_anchor_id") or meta.get("anchor_id") or "").strip(),
                "anchor_kind": str(meta.get("anchor_kind") or "").strip(),
            },
            rank=30,
        )
    return out


def _primary_evidence_quality_score(raw: dict, *, claim: str = "", source: str = "") -> float:
    text = _primary_evidence_text(raw)
    heading = str(raw.get("heading_path") or raw.get("headingPath") or "").strip()
    clean = _clean_evidence_display_text(text, max_len=700)
    readable = _pick_readable_evidence_text(
        text,
        source=source,
        title=heading,
        claim=claim,
        heading=heading,
        max_len=520,
    )
    scoring_text = readable or clean
    score = _evidence_sentence_quality(scoring_text, claim=claim, heading=heading, title=source)
    if readable:
        score += 2.0
    else:
        score -= 2.0
    if _REF_PRIMARY_LOW_VALUE_RE.search(clean):
        score -= 6.0
    try:
        if _looks_low_value_citation_context(clean):
            score -= 3.0
    except Exception:
        pass
    if str(raw.get("block_id") or raw.get("blockId") or "").strip():
        score += 0.2
    if str(raw.get("anchor_id") or raw.get("anchorId") or "").strip():
        score += 0.2
    try:
        score -= min(0.8, max(0, int(raw.get("_rank") or 0)) * 0.04)
    except Exception:
        pass
    return float(score)


def _primary_evidence_claim_from_ref_hit(hit: dict | None) -> str:
    if not isinstance(hit, dict):
        return ""
    ui_meta = hit.get("ui_meta") if isinstance(hit.get("ui_meta"), dict) else {}
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    ref_pack = meta.get("ref_pack") if isinstance(meta.get("ref_pack"), dict) else {}
    return str(
        ui_meta.get("summary_line")
        or ui_meta.get("card_summary")
        or ui_meta.get("why_line")
        or ref_pack.get("what")
        or ""
    ).strip()


def _primary_evidence_from_ref_hit(hit: dict | None) -> dict:
    candidates = _primary_evidence_candidates_from_ref_hit(hit)
    if not candidates:
        return {}
    meta = hit.get("meta") if isinstance(hit, dict) and isinstance(hit.get("meta"), dict) else {}
    source = str(meta.get("source_name") or meta.get("source_path") or "").strip()
    claim = _primary_evidence_claim_from_ref_hit(hit)
    candidates.sort(
        key=lambda item: (
            _primary_evidence_quality_score(item, claim=claim, source=source),
            -int(item.get("_rank") or 0),
        ),
        reverse=True,
    )
    best = dict(candidates[0])
    best.pop("_rank", None)
    return best


def _abstract_primary_evidence_from_source(source_path: str) -> dict:
    raw_path = str(source_path or "").strip()
    if not raw_path:
        return {}
    path = Path(raw_path)
    if not path.is_file():
        # Persisted reference packs expose root-relative ``kb-source/...`` IDs
        # rather than private absolute paths. Resolve those IDs before reading
        # source blocks so answer-aligned citation repair works in API responses,
        # not only in in-process tests using absolute paths.
        try:
            from api.reference_ui import _resolve_source_md_path

            resolved = _resolve_source_md_path(raw_path)
        except Exception:
            resolved = None
        if isinstance(resolved, Path):
            path = resolved
    if not path.is_file() or path.suffix.lower() != ".md":
        return {}
    try:
        blocks = task_runtime.load_source_blocks(path)
    except Exception:
        return {}
    candidates: list[dict] = []
    for block in list(blocks or []):
        if not isinstance(block, dict):
            continue
        heading = str(block.get("heading_path") or block.get("heading") or "").strip()
        text = str(block.get("text") or block.get("raw_text") or "").strip()
        if "abstract" not in heading.lower() or not text or text.lower() == "abstract":
            continue
        candidates.append(
            {
                "source_path": raw_path,
                "heading_path": heading,
                "snippet": text,
                "highlight_snippet": text,
                "block_id": str(block.get("block_id") or "").strip(),
                "anchor_id": str(block.get("anchor_id") or "").strip(),
                "anchor_kind": str(block.get("anchor_kind") or "paragraph").strip() or "paragraph",
                "page_start": int(block.get("page_start") or 0),
                "page_end": int(block.get("page_end") or 0),
                "strict_locate": True,
            }
        )
    if not candidates:
        return {}
    candidates.sort(key=lambda item: len(str(item.get("snippet") or "")), reverse=True)
    return dict(candidates[0])


def _source_primary_evidence_matching(
    source_path: str,
    required_patterns: tuple[str, ...],
    *,
    preserve_full_block: bool = False,
) -> dict:
    raw_path = str(source_path or "").strip()
    if not raw_path or not required_patterns:
        return {}
    path = Path(raw_path)
    if not path.is_file():
        try:
            from api.reference_ui import _resolve_source_md_path

            resolved = _resolve_source_md_path(raw_path)
        except Exception:
            resolved = None
        if isinstance(resolved, Path):
            path = resolved
    if not path.is_file() or path.suffix.lower() != ".md":
        return {}
    try:
        blocks = task_runtime.load_source_blocks(path)
    except Exception:
        return {}
    rows: list[tuple[float, dict]] = []
    for block in list(blocks or []):
        if not isinstance(block, dict):
            continue
        kind = str(block.get("kind") or "").strip().lower()
        if kind in {"heading", "code"}:
            continue
        heading = str(block.get("heading_path") or block.get("heading") or "").strip()
        if re.search(
            r"(?i)\b(?:references|bibliography|author biographies?|acknowledg(?:e)?ments?)\b",
            heading,
        ):
            continue
        text = str(block.get("text") or block.get("raw_text") or "").strip()
        if len(text) < 30 or not all(re.search(pattern, text, flags=re.I) for pattern in required_patterns):
            continue
        sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
            if part.strip()
        ]
        focused_parts: list[str] = []
        for pattern in required_patterns:
            sentence = next(
                (
                    part
                    for part in sentences
                    if re.search(pattern, part, flags=re.I)
                ),
                "",
            )
            if sentence and sentence not in focused_parts:
                focused_parts.append(sentence)
        focused_text = " ".join(focused_parts).strip()
        if not focused_text or not all(
            re.search(pattern, focused_text, flags=re.I)
            for pattern in required_patterns
        ):
            focused_text = re.sub(r"\s+", " ", text).strip()
        elif preserve_full_block:
            focused_text = re.sub(r"\s+", " ", text).strip()
        heading_low = heading.lower()
        score = float(len(required_patterns) * 4)
        if "abstract" in heading_low:
            score += 3.0
        if kind == "paragraph":
            score += 1.0
        score -= min(3.0, max(0.0, (len(text) - 900) / 900.0))
        rows.append(
            (
                score,
                {
                    "source_path": raw_path,
                    "heading_path": heading,
                    "snippet": focused_text,
                    "highlight_snippet": focused_text,
                    "block_id": str(block.get("block_id") or "").strip(),
                    "anchor_id": str(block.get("anchor_id") or "").strip(),
                    "anchor_kind": str(block.get("anchor_kind") or kind or "paragraph").strip(),
                    "page_start": int(block.get("page_start") or 0),
                    "page_end": int(block.get("page_end") or block.get("page_start") or 0),
                    "selection_reason": "answer_aligned_block",
                    "strict_locate": True,
                },
            )
        )
    if not rows:
        return {}
    rows.sort(key=lambda item: (item[0], -len(str(item[1].get("snippet") or ""))), reverse=True)
    return dict(rows[0][1])


def _claim_distinctive_source_primary_evidence(detail: dict | None) -> dict:
    """Recover a precise source block when a citation points at the wrong passage.

    A generated answer can cite the right retrieved paper while a secondary
    snippet selector binds the card to a different passage in that paper.  Two
    distinctive method/entity tokens from the answer are conservative enough
    to re-open the source and recover the matching block without broad semantic
    guessing.  The full block is retained so the decisive result sentence is
    not lost when the tokens occur in neighbouring sentences.
    """

    row = detail if isinstance(detail, dict) else {}
    source_path = str(row.get("source_path") or row.get("sourcePath") or "").strip()
    claim = " ".join(
        part
        for part in (
            str(row.get("answer_claim") or "").strip(),
            " ".join(str(value or "").strip() for value in list(row.get("answer_claims") or [])),
        )
        if part
    )
    if not source_path or not claim:
        return {}
    stopwords = {
        "api", "dl", "dnn", "figure", "lpr", "markdown", "paper", "pdf",
        "result", "results", "section", "spi", "system", "table",
    }
    tokens: list[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", claim):
        token_low = token.lower()
        distinctive_shape = (
            token.isupper()
            or any(char.isdigit() for char in token)
            or (any(char.isupper() for char in token[1:]) and any(char.islower() for char in token))
        )
        venue_year_token = bool(
            re.fullmatch(r"(?:aaai|cvpr|eccv|iccv|ieee|lpr)-?(?:19|20)\d{2}", token_low)
        )
        if (
            not distinctive_shape
            or token_low in stopwords
            or venue_year_token
            or token_low in {item.lower() for item in tokens}
        ):
            continue
        tokens.append(token)
        if len(tokens) >= 3:
            break
    if len(tokens) < 2:
        return {}
    existing = str(
        row.get("evidence_quote") or row.get("summary_line") or row.get("raw") or ""
    ).lower()
    if all(token.lower() in existing for token in tokens):
        return {}
    patterns = tuple(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])" for token in tokens)
    return _source_primary_evidence_matching(
        source_path,
        patterns,
        preserve_full_block=True,
    )


def _mentions_s2ism(value: str) -> bool:
    normalized = str(value or "").lower().translate(str.maketrans({"²": "2", "₂": "2"}))
    compact = re.sub(r"[^a-z0-9]+", "", normalized)
    return "s2ism" in compact


def _s2ism_capability_claim(value: str) -> bool:
    text = str(value or "")
    low = text.lower()
    wants_super_resolution = bool(
        "超分辨" in text
        or "super-resolution" in low
        or "super resolution" in low
    )
    wants_optical_sectioning = bool("光学切片" in text or "optical sectioning" in low)
    return _mentions_s2ism(text) and wants_super_resolution and wants_optical_sectioning
