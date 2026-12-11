from __future__ import annotations

from pathlib import Path
import re
from typing import Any
from api.reference_local_source_meta import public_citation_meta
from kb.path_safety import root_relative_file_id


_PUBLIC_REFS_INTERNAL_KEYS = frozenset(
    {
        "explicit_doc_match_score",
        "pipeline_debug",
        "polish_detail",
        "render_attempts",
        "render_built_at",
        "render_error",
        "render_error_detail",
        "render_evidence_sig",
        "rendered_payload_sig",
        "rendered_payload",
        "scores",
    }
)
_PUBLIC_REFS_PACK_KEYS = frozenset(
    {
        "display_state",
        "enrichment_pending",
        "guide_filter",
        "hits",
        "mode",
        "payload_mode",
        "pending",
        "pending_hit_count",
        "primary_evidence",
        "primary_evidence_heading_path",
        "prompt",
        "prompt_sig",
        "render_locale",
        "render_status",
        "suggestion",
        "suppression_reason",
        "updated_at",
        "user_msg_id",
    }
)
_PUBLIC_REFS_HIT_KEYS = frozenset({"meta", "score", "text", "ui_meta"})
_PUBLIC_REFS_HIT_META_KEYS = frozenset(
    {
        "citation_meta",
        "heading_path",
        "page",
        "page_end",
        "page_start",
        "primary_evidence",
        "ref_answer_citation_num",
        "ref_best_heading_path",
        "ref_headings",
        "ref_locs",
        "ref_overview_snippets",
        "ref_pack_state",
        "ref_show_snippets",
        "ref_snippets",
        "source_name",
        "source_path",
    }
)
_PUBLIC_REFS_UI_META_KEYS = frozenset(
    {
        "anchor_match_score",
        "anchor_target_kind",
        "anchor_target_number",
        "can_open",
        "cardView",
        "card_view",
        "card_view_contract_version",
        "citation_meta",
        "display_name",
        "heading_path",
        "page_end",
        "page_start",
        "polish_source",
        "polish_status",
        "primary_evidence",
        "primary_evidence_heading_path",
        "primary_evidence_source",
        "reader_open",
        "render_locale",
        "score",
        "score_pending",
        "score_tier",
        "section_label",
        "semantic_badges",
        "source_path",
        "subsection_label",
        "summary_basis",
        "summary_generation",
        "summary_kind",
        "summary_label",
        "summary_line",
        "summary_polish_status",
        "summary_source",
        "summary_title",
        "why_basis",
        "why_generation",
        "why_line",
        "why_polish_status",
    }
)
_PUBLIC_REFS_PATH_KEYS = frozenset(
    {
        "md_path",
        "path",
        "pdf_path",
        "source_path",
        "sourcepath",
    }
)


def _public_refs_absolute_path(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    return bool(re.match(r"^[A-Za-z]:[\\/]", text)) or text.startswith(("/", "\\\\"))


def _public_refs_functional_source_path(*, parents: tuple[object, ...], key: str) -> bool:
    if key not in {"source_path", "sourcepath"}:
        return False
    parent = str(parents[-1] if parents else "").strip().lower()
    return parent in {"meta", "reader_open", "ui_meta"}


def _public_refs_source_label(value: Any) -> Any:
    if not isinstance(value, str) or not _public_refs_absolute_path(value):
        return value
    parts = [part for part in re.split(r"[\\/]", value.strip().rstrip("\\/")) if part]
    return parts[-1] if parts else ""


def _public_refs_source_identifier(value: Any, *, source_roots: tuple[Any, ...]) -> Any:
    if not isinstance(value, str) or not _public_refs_absolute_path(value):
        return value
    source_id = root_relative_file_id(value, list(source_roots))
    return source_id or _public_refs_source_label(value)


def _public_refs_value(
    value: Any,
    *,
    parents: tuple[object, ...] = (),
    source_roots: tuple[Any, ...] = (),
) -> Any:
    if isinstance(value, dict):
        out: dict = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            key_norm = key.strip().lower()
            if key_norm in _PUBLIC_REFS_INTERNAL_KEYS:
                continue
            if (
                key_norm in _PUBLIC_REFS_PATH_KEYS
                and _public_refs_absolute_path(raw_value)
                and not _public_refs_functional_source_path(parents=parents, key=key_norm)
            ):
                continue
            if (
                key_norm in {"source_path", "sourcepath"}
                and _public_refs_absolute_path(raw_value)
                and _public_refs_functional_source_path(parents=parents, key=key_norm)
            ):
                out[raw_key] = _public_refs_source_identifier(
                    raw_value,
                    source_roots=source_roots,
                )
                continue
            if key_norm in {"display_name", "source_name", "sourcename"}:
                out[raw_key] = _public_refs_source_label(raw_value)
                continue
            if key_norm == "citation_meta" and isinstance(raw_value, dict):
                out[raw_key] = public_citation_meta(raw_value)
                continue
            out[raw_key] = _public_refs_value(
                raw_value,
                parents=(*parents, raw_key),
                source_roots=source_roots,
            )
        return out
    if isinstance(value, list):
        return [
            _public_refs_value(
                item,
                parents=(*parents, index),
                source_roots=source_roots,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return [
            _public_refs_value(
                item,
                parents=(*parents, index),
                source_roots=source_roots,
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, str) and _public_refs_absolute_path(value):
        return _public_refs_source_label(value)
    return value


def _public_refs_allowed_dict(value: Any, allowed_keys: frozenset[str]) -> dict:
    if not isinstance(value, dict):
        return {}
    return {
        key: raw_value
        for key, raw_value in value.items()
        if str(key) in allowed_keys
    }


def _public_refs_hit_projection(hit: Any, *, source_roots: tuple[Any, ...]) -> dict:
    hit_out = _public_refs_allowed_dict(hit, _PUBLIC_REFS_HIT_KEYS)
    if "meta" in hit_out:
        hit_out["meta"] = _public_refs_allowed_dict(
            hit_out.get("meta"),
            _PUBLIC_REFS_HIT_META_KEYS,
        )
    if "ui_meta" in hit_out:
        hit_out["ui_meta"] = _public_refs_allowed_dict(
            hit_out.get("ui_meta"),
            _PUBLIC_REFS_UI_META_KEYS,
        )
    projected = _public_refs_value(hit_out, source_roots=source_roots)
    return projected if isinstance(projected, dict) else {}


def _public_refs_pack_projection(pack: Any, *, source_roots: tuple[Any, ...]) -> dict:
    pack_out = _public_refs_allowed_dict(pack, _PUBLIC_REFS_PACK_KEYS)
    if "guide_filter" in pack_out:
        pack_out["guide_filter"] = _public_refs_allowed_dict(
            pack_out.get("guide_filter"),
            frozenset(
                {
                    "active",
                    "filtered_hit_count",
                    "guide_source_name",
                    "hidden_self_source",
                }
            ),
        )
    pack_out["hits"] = [
        _public_refs_hit_projection(hit, source_roots=source_roots)
        for hit in list(pack_out.get("hits") or [])
        if isinstance(hit, dict)
    ]
    projected = _public_refs_value(pack_out, source_roots=source_roots)
    return projected if isinstance(projected, dict) else {}


def public_refs_payload_projection(
    payload: dict | None,
    *,
    source_roots: list[Path | str | None] | None = None,
) -> dict:
    """Return the ordinary references API shape without internal diagnostics."""
    if not isinstance(payload, dict):
        return {}
    return {
        raw_user_msg_id: _public_refs_pack_projection(
            raw_pack,
            source_roots=tuple(source_roots or ()),
        )
        for raw_user_msg_id, raw_pack in payload.items()
        if isinstance(raw_pack, dict)
    }
