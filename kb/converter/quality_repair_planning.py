from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


CONVERSION_QUALITY_RESULT_FILENAME = "conversion_quality_result.json"
CONVERSION_QUALITY_RULES_VERSION = 25
MAX_CONVERSION_REPAIR_ATTEMPTS = 30


def _dedupe_codes(codes: list[str]) -> list[str]:
    out: list[str] = []
    for raw in codes:
        code = str(raw or "").strip().lower()
        if code and code not in out:
            out.append(code)
    return out


def conversion_retry_profile_signature(
    source_pdf_path: Path | str | None,
    *,
    speed_mode: str,
    no_llm: bool,
    settings: Any | None = None,
) -> str:
    """Identify when a repeated source conversion has materially new inputs.

    API-key values are never included.  Presence, provider/model routing, source
    stat, and the quality-rules version are sufficient to reopen a previously
    exhausted retry after the user fixes model configuration or replaces a PDF.
    """

    source = Path(source_pdf_path).expanduser() if source_pdf_path else None
    try:
        stat = source.stat() if source is not None else None
    except Exception:
        stat = None
    payload = {
        "source_path": str(source.resolve()) if source is not None else "",
        "source_size": int(stat.st_size) if stat is not None else 0,
        "source_mtime_ns": int(stat.st_mtime_ns) if stat is not None else 0,
        "speed_mode": str(speed_mode or "").strip().lower(),
        "no_llm": bool(no_llm),
        "text_configured": bool(getattr(settings, "text_api_key", None)),
        "text_base_url": str(getattr(settings, "text_base_url", "") or "").strip(),
        "text_model": str(getattr(settings, "text_model", "") or "").strip(),
        "vision_configured": bool(getattr(settings, "vision_api_key", None)),
        "vision_base_url": str(getattr(settings, "vision_base_url", "") or "").strip(),
        "vision_model": str(getattr(settings, "vision_model", "") or "").strip(),
        "quality_rules_version": CONVERSION_QUALITY_RULES_VERSION,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:24]


def conversion_retry_exhaustion(
    report: Mapping[str, Any] | None,
    *,
    current_profile_signature: str = "",
) -> dict[str, Any]:
    """Return terminal retry state after one source recovery cycle stayed blocked."""

    payload = report if isinstance(report, Mapping) else {}
    attempts = [item for item in list(payload.get("repair_attempts") or []) if isinstance(item, Mapping)]
    if not attempts:
        return {"exhausted": False}
    for gate_index in range(len(attempts) - 1, -1, -1):
        gate = attempts[gate_index]
        if str(gate.get("event") or "").strip().lower() != "post_convert_quality_gate":
            continue
        if str(gate.get("status") or "").strip().lower() not in {"blocked", "failed", "error"}:
            return {"exhausted": False}
        if str(gate.get("action") or "").strip().lower() != "reconvert":
            return {"exhausted": False}
        gate_extra = gate.get("extra") if isinstance(gate.get("extra"), Mapping) else {}
        gate_signature = str(gate_extra.get("profile_signature") or "").strip()
        current_signature = str(current_profile_signature or "").strip()
        if current_signature and gate_signature and current_signature != gate_signature:
            return {"exhausted": False, "profile_changed": True}

        gate_task_id = str(gate.get("task_id") or "").strip()
        completed_retry: Mapping[str, Any] | None = None
        for previous in reversed(attempts[:gate_index]):
            previous_task_id = str(previous.get("task_id") or "").strip()
            if gate_task_id and previous_task_id and previous_task_id != gate_task_id:
                continue
            event = str(previous.get("event") or "").strip().lower()
            status = str(previous.get("status") or "").strip().lower()
            if status not in {"success", "accepted", "ready", "partial"}:
                continue
            if event == "source_quality_retry_finished":
                completed_retry = previous
                break
            if event == "conversion_finished" and str(previous.get("repair_run_id") or "").strip():
                completed_retry = previous
                break
        if completed_retry is None:
            return {"exhausted": False}

        issue_codes = sorted(
            {
                str(code or "").strip().lower()
                for code in list(gate.get("issue_codes") or [])
                if str(code or "").strip()
            }
        )
        previous_issue_codes = sorted(
            {
                str(code or "").strip().lower()
                for code in list(completed_retry.get("issue_codes") or [])
                if str(code or "").strip()
            }
        )
        if not issue_codes or not previous_issue_codes or issue_codes != previous_issue_codes:
            return {
                "exhausted": False,
                "issue_signature_changed": bool(issue_codes and previous_issue_codes),
            }
        return {
            "exhausted": True,
            "profile_signature": gate_signature,
            "task_id": gate_task_id,
            "issue_codes": issue_codes,
            "reason": (
                "The system completed a source reconversion with the same inputs, "
                "but the blocking quality signature remained. Identical retries are suppressed."
            ),
        }
    return {"exhausted": False}


CONVERSION_REPAIR_STRATEGIES: dict[str, dict[str, Any]] = {
    "missing_markdown": {
        "label": "Convert the PDF because no Markdown output exists",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "No converted Markdown exists, so the source PDF must be converted.",
        "strategies": [],
    },
    "missing_images": {
        "label": "Reconvert the paper to rebuild missing image assets",
        "safe": False,
        "action": "reconvert",
        "scope": "assets",
        "speed_mode": "normal",
        "reason": "Markdown references image assets that are missing on disk.",
        "strategies": ["repair_missing_image_links"],
    },
    "mojibake": {
        "label": "Reconvert with vision mode to avoid encoding artifacts",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "Encoding artifacts usually originate in extraction and should not be indexed.",
        "strategies": [],
    },
    "detached_accents": {
        "label": "Reattach detached accents in extracted names",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "The detected encoding artifacts are limited to safely reattachable name accents.",
        "strategies": ["normalize_detached_accents"],
    },
    "weak_structure": {
        "label": "Reconvert with higher-quality structure extraction",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "The output has too little heading structure for reliable retrieval and location.",
        "strategies": [],
    },
    "missing_references": {
        "label": "Reconvert to recover the reference section",
        "safe": False,
        "action": "reconvert",
        "scope": "references",
        "speed_mode": "normal",
        "reason": "The bibliography is missing, which breaks upstream citations and metadata repair.",
        "strategies": [],
    },
    "source_text_loss": {
        "label": "Reconvert because body text appears to be missing from the Markdown",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "The converted Markdown is much shorter than the source PDF or reaches references before recovering the body.",
        "strategies": [],
    },
    "missing_source_pages": {
        "label": "Recover missing PDF page text into Markdown",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "One or more source PDF pages have too little text represented in Markdown.",
        "strategies": ["recover_missing_source_pages"],
    },
    "source_page_marker_alignment": {
        "label": "Realign Markdown page anchors from the source PDF",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "The source PDF page starts do not line up with the Markdown page anchors.",
        "strategies": ["realign_page_markers_from_pdf", "recover_missing_source_pages"],
    },
    "source_page_count_mismatch": {
        "label": "Reconvert pages missing from the Markdown page sequence",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "Multiple source PDF pages are absent from the Markdown page-marker sequence.",
        "strategies": [],
    },
    "source_table_page_alignment": {
        "label": "Move page anchors before tables found on the next source page",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "A table has a high-confidence source-page match, but the next page anchor is currently placed after it.",
        "strategies": ["realign_table_page_markers_from_pdf"],
    },
    "reference_index_truncated": {
        "label": "Rebuild the reference section from the source PDF text layer",
        "safe": True,
        "action": "autofix",
        "scope": "references",
        "reason": "The visible reference lines are interrupted or not extractable as a complete reference index.",
        "strategies": ["pdf_reference_backfill"],
    },
    "references_before_body": {
        "label": "Move an early References block behind recovered body sections",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["move_early_references_to_end"],
    },
    "analyzer_errors": {
        "label": "Run deterministic Markdown post-processing",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": [
            "repair_detached_table_rows",
            "repair_inline_math_boundaries",
            "normalize_markdown_tables",
            "demote_malformed_numbered_headings",
            "postprocess_markdown",
            "balance_display_math",
            "figure_metadata_captions",
        ],
    },
    "analyzer_warnings": {
        "label": "Normalize headings, captions, tables, and layout noise",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": [
            "normalize_markdown_tables",
            "postprocess_markdown",
            "figure_metadata_captions",
            "pdf_text_captions",
            "recover_ambiguous_table_pages",
        ],
    },
    "collapsed_table_rows": {
        "label": "Recover collapsed table rows or preserve the source PDF page",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Multiple logical data rows were packed into cells with literal HTML break markers.",
        "strategies": ["recover_ambiguous_table_pages", "normalize_markdown_tables"],
    },
    "ambiguous_table_break_rows": {
        "label": "Preserve ambiguous tables as source PDF page evidence",
        "safe": True,
        "action": "autofix",
        "scope": "pages",
        "reason": "When row coordinates cannot be reconstructed safely, retain the original PDF page image and text layer instead of guessing cells.",
        "strategies": ["recover_ambiguous_table_pages"],
    },
    "duplicate_table_representations": {
        "label": "Remove a nearby lower-quality duplicate table",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "The same table data appears in nearby compact and structured representations.",
        "strategies": ["normalize_markdown_tables"],
    },
    "fragmented_table_columns": {
        "label": "Reconvert a table with fragmented columns",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "A wide table contains broken header and decimal fragments that cannot be safely realigned from Markdown alone.",
        "strategies": [],
    },
    "missing_abstract": {
        "label": "Infer and insert Abstract heading from front matter",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["abstract_heading_only", "postprocess_markdown"],
    },
    "missing_page_markers": {
        "label": "Insert a fallback page anchor at the Markdown start",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["ensure_page_anchor"],
    },
    "page_marker_gaps": {
        "label": "Normalize duplicate or out-of-order page anchors",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["realign_page_markers_from_pdf", "normalize_page_markers", "postprocess_markdown"],
    },
    "missing_captions": {
        "label": "Recover visible captions from alt text and figure metadata sidecars",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["postprocess_markdown", "figure_metadata_captions", "pdf_text_captions"],
    },
    "unclosed_display_math": {
        "label": "Close a trailing display-math block when the delimiter is unbalanced",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["balance_display_math"],
    },
    "conversion_retry_math_text": {
        "label": "Recover unresolved math text from its source PDF page",
        "safe": True,
        "action": "autofix",
        "scope": "pages",
        "reason": "Retain visual evidence and recover authoritative prose from the same PDF page.",
        "strategies": ["recover_conversion_retry_pages"],
    },
    "conversion_retry_equation": {
        "label": "Ground equation fallbacks in their source PDF pages",
        "safe": True,
        "action": "autofix",
        "scope": "pages",
        "reason": "Keep the equation image and add the authoritative text layer from the same PDF page.",
        "strategies": ["recover_conversion_retry_pages"],
    },
    "conversion_retry_other": {
        "label": "Review unresolved conversion retries",
        "safe": False,
        "action": "review",
        "scope": "document",
        "reason": "The Markdown contains an unresolved converter retry marker with an unrecognized kind.",
        "strategies": [],
    },
    "prose_fidelity": {
        "label": "Restore notation, heading levels and page continuations",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Detected a prose continuation, flattened scientific notation or a non-section heading.",
        "strategies": ["repair_prose_fidelity"],
    },
    "fragmented_pdf_prose": {
        "label": "Rejoin PDF-verified paragraph fragments",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Consecutive Markdown fragments match one complete, unique PDF paragraph with verified layout and math fonts.",
        "strategies": ["repair_pdf_paragraphs"],
    },
    "prose_dominant_display_math": {
        "label": "Unwrap prose captured as display math",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Natural-language prose was captured inside a display-math block, which breaks reading and formula rendering.",
        "strategies": ["unwrap_prose_display_math", "postprocess_markdown"],
    },
    "display_math_markdown_link": {
        "label": "Reconvert Markdown links captured inside display math",
        "safe": False,
        "action": "reconvert",
        "scope": "document",
        "speed_mode": "normal",
        "reason": "A Markdown link appears inside display math and cannot be rendered as valid TeX.",
        "strategies": [],
    },
    "source_page_text_corruption": {
        "label": "Reconvert source pages with damaged column or line-wrap text",
        "safe": False,
        "action": "reconvert",
        "scope": "pages",
        "speed_mode": "normal",
        "reason": (
            "One or more converted pages reversed prose columns or lost parts of words at line wraps, "
            "so those pages are not reliable enough for retrieval or answer evidence."
        ),
        "strategies": ["recover_corrupted_source_pages", "postprocess_markdown"],
    },
    "source_page_prose_omission": {
        "label": "Restore source-proven words missing from interior prose",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": (
            "One or more converted pages dropped source-proven words from the middle of long prose blocks, "
            "so bounded differences are restored from the PDF text layer before indexing."
        ),
        "strategies": ["recover_source_prose_omissions", "postprocess_markdown"],
    },
    "numeric_only_headings": {
        "label": "Demote plot-axis numbers captured as headings",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Numeric plot labels were captured as document headings and would distort reader navigation.",
        "strategies": ["postprocess_markdown"],
    },
    "plain_method_subheadings": {
        "label": "Promote recognized Methods subsection titles",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Recognized Methods subsection titles were left as body text, weakening navigation and retrieval paths.",
        "strategies": ["postprocess_markdown"],
    },
    "heading_level_jumps": {
        "label": "Rebalance heading levels using the established heading policy",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "strategies": ["normalize_heading_levels"],
    },
    "collapsed_heading_hierarchy": {
        "label": "Promote collapsed review-paper headings for better navigation",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "A review-style paper has many section headings collapsed under H3, which weakens reader navigation and retrieval heading paths.",
        "strategies": ["promote_collapsed_review_headings"],
    },
    "stray_inline_math": {
        "label": "Clean stray inline math markup",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Prose contains bare LaTeX or OCR math leftovers that should be normalized as inline math.",
        "strategies": ["postprocess_markdown", "promote_collapsed_review_headings"],
    },
    "adjacent_inline_math_superscript": {
        "label": "Repair a detached numeric superscript beside an inline formula",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Adjacent inline-math delimiters produce invalid KaTeX; the surrounding formula and punctuation distinguish a unit power from a citation marker.",
        "strategies": ["postprocess_markdown"],
    },
    "legacy_numeric_superscript_citation": {
        "label": "Normalize a legacy numeric superscript citation",
        "safe": True,
        "action": "autofix",
        "scope": "markdown",
        "reason": "Raw HTML or LaTeX superscript citation wrappers render as source markup unless they are normalized to canonical citation brackets.",
        "strategies": ["postprocess_markdown"],
    },
    "printed_equation_images": {
        "label": "Check complex formulas in the original page images",
        "safe": False,
        "action": "review",
        "scope": "manual",
        "reason": "The original notation is preserved as an image. Verify symbols and indices visually.",
        "strategies": [],
    },
    "unresolved_pdf_glyphs": {
        "label": "Check undecodable symbols against the original PDF",
        "safe": False,
        "action": "review",
        "scope": "manual",
        "reason": "The font or the printed glyphs do not identify a unique symbol. Verify the affected pages.",
        "strategies": [],
    },
    "out_of_order_sections": {
        "label": "Review numbered sections that appear out of source order",
        "safe": False,
        "action": "review",
        "scope": "document",
        "reason": "A later numbered section appears before an earlier one, which can indicate cross-page text displacement.",
        "strategies": ["restore_numbered_headings_from_pdf", "demote_malformed_numbered_headings"],
    },
}


def conversion_repair_strategy_for_issue(code: str) -> dict[str, Any]:
    clean = str(code or "").strip().lower()
    strategy = CONVERSION_REPAIR_STRATEGIES.get(clean)
    if not strategy:
        return {
            "label": "",
            "safe": False,
            "strategies": [],
        }
    return {
        "label": str(strategy.get("label") or ""),
        "safe": bool(strategy.get("safe")),
        "action": str(strategy.get("action") or ("autofix" if bool(strategy.get("safe")) else "")),
        "scope": str(strategy.get("scope") or ""),
        "speed_mode": str(strategy.get("speed_mode") or ""),
        "reason": str(strategy.get("reason") or ""),
        "strategies": [str(item) for item in list(strategy.get("strategies") or []) if str(item or "").strip()],
    }


def conversion_quality_result_path(md_path: Path | str) -> Path:
    return Path(md_path).expanduser().parent / CONVERSION_QUALITY_RESULT_FILENAME


def plan_conversion_quality_repair(issue_codes: list[str] | None, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    codes = []
    seen: set[str] = set()
    for raw in list(issue_codes or []):
        code = str(raw or "").strip().lower()
        if code and code not in seen:
            seen.add(code)
            codes.append(code)
    issue_actions: list[dict[str, Any]] = []
    reconvert_actions: list[dict[str, Any]] = []
    autofix_actions: list[dict[str, Any]] = []
    review_actions: list[dict[str, Any]] = []
    for code in codes:
        strategy = conversion_repair_strategy_for_issue(code)
        action = str(strategy.get("action") or "").strip() or ("autofix" if bool(strategy.get("safe")) else "review")
        row = {
            "code": code,
            "action": action,
            "safe": bool(strategy.get("safe")),
            "scope": str(strategy.get("scope") or ""),
            "label": str(strategy.get("label") or code),
            "reason": str(strategy.get("reason") or ""),
            "speed_mode": str(strategy.get("speed_mode") or ""),
            "strategies": list(strategy.get("strategies") or []),
        }
        issue_actions.append(row)
        if action == "reconvert":
            reconvert_actions.append(row)
        elif action == "autofix":
            autofix_actions.append(row)
        else:
            review_actions.append(row)

    if reconvert_actions:
        scope_priority = {"document": 5, "pages": 4, "assets": 3, "references": 2, "markdown": 1}
        primary = sorted(
            reconvert_actions,
            key=lambda item: scope_priority.get(str(item.get("scope") or ""), 0),
            reverse=True,
        )[0]
        return {
            "action": "reconvert",
            "scope": str(primary.get("scope") or "document"),
            "speed_mode": str(primary.get("speed_mode") or "normal") or "normal",
            "no_llm": False,
            "replace": True,
            "md_autofix_first": bool(autofix_actions),
            "reason": str(primary.get("reason") or primary.get("label") or "Source conversion needs repair."),
            "issue_codes": codes,
            "reconvert_issue_codes": [str(item.get("code") or "") for item in reconvert_actions],
            "autofix_issue_codes": [str(item.get("code") or "") for item in autofix_actions],
            "review_issue_codes": [str(item.get("code") or "") for item in review_actions],
            "issue_actions": issue_actions,
            "metrics": dict(metrics or {}),
        }
    if autofix_actions:
        return {
            "action": "autofix",
            "scope": "markdown",
            "speed_mode": "",
            "no_llm": False,
            "replace": False,
            "md_autofix_first": True,
            "reason": (
                "Some issues can be repaired automatically. Others require manual review."
                if review_actions else "Remaining issues are covered by deterministic Markdown repair."
            ),
            "issue_codes": codes,
            "reconvert_issue_codes": [],
            "autofix_issue_codes": [str(item.get("code") or "") for item in autofix_actions],
            "review_issue_codes": [str(item.get("code") or "") for item in review_actions],
            "issue_actions": issue_actions,
            "metrics": dict(metrics or {}),
        }
    if review_actions:
        return {
            "action": "review",
            "scope": "manual",
            "speed_mode": "",
            "no_llm": False,
            "replace": False,
            "md_autofix_first": False,
            "reason": "The remaining issues do not have a safe automated repair yet.",
            "issue_codes": codes,
            "reconvert_issue_codes": [],
            "autofix_issue_codes": [],
            "review_issue_codes": [str(item.get("code") or "") for item in review_actions],
            "issue_actions": issue_actions,
            "metrics": dict(metrics or {}),
        }
    return {
        "action": "none",
        "scope": "",
        "speed_mode": "",
        "no_llm": False,
        "replace": False,
        "md_autofix_first": False,
        "reason": "No conversion quality issues detected.",
        "issue_codes": [],
        "reconvert_issue_codes": [],
        "autofix_issue_codes": [],
        "review_issue_codes": [],
        "issue_actions": [],
        "metrics": dict(metrics or {}),
    }


_PERSISTENT_SOURCE_AUTOFIX_ISSUES = {
    "page_marker_gaps",
    "source_page_marker_alignment",
    "source_table_page_alignment",
    "source_page_prose_omission",
    "conversion_retry_math_text",
    "conversion_retry_equation",
}


def _persistent_source_autofix_codes(repair_result: Mapping[str, Any]) -> set[str]:
    attempted = {
        str(code or "").strip().lower()
        for code in list(repair_result.get("attempted_issue_codes") or repair_result.get("issue_codes_before") or [])
        if str(code or "").strip()
    }
    remaining = {
        str(code or "").strip().lower()
        for code in list(repair_result.get("remaining_issue_codes") or [])
        if str(code or "").strip()
    }
    return attempted & remaining & _PERSISTENT_SOURCE_AUTOFIX_ISSUES


def _escalate_persistent_source_autofix(
    repair_plan: dict[str, Any],
    repair_result: Mapping[str, Any],
    *,
    source_available: bool,
) -> dict[str, Any]:
    """Stop offering a deterministic repair when the same source issue survives it."""
    persistent = _persistent_source_autofix_codes(repair_result)
    if not persistent:
        return repair_plan

    plan = dict(repair_plan)
    page_scoped = persistent == {"source_page_prose_omission"}
    persistent_reason = (
        "Source-proven prose omissions remain after bounded text-layer repair."
        if page_scoped
        else "Page anchors remain inconsistent after deterministic Markdown repair."
    )
    issue_actions: list[dict[str, Any]] = []
    for raw in list(plan.get("issue_actions") or []):
        row = dict(raw) if isinstance(raw, Mapping) else {}
        code = str(row.get("code") or "").strip().lower()
        if code in persistent:
            row.update(
                {
                    "action": "reconvert",
                    "safe": False,
                    "scope": "pages" if page_scoped else "document",
                    "reason": persistent_reason,
                    "speed_mode": "normal",
                    "strategies": ["source_reconversion"],
                }
            )
        issue_actions.append(row)

    autofix_codes = [
        str(code)
        for code in list(plan.get("autofix_issue_codes") or [])
        if str(code).strip().lower() not in persistent
    ]
    if source_available:
        plan.update(
            {
                "action": "reconvert",
                "scope": "pages" if page_scoped else "document",
                "speed_mode": "normal",
                "no_llm": False,
                "replace": True,
                "md_autofix_first": bool(autofix_codes),
                "reason": (
                    "Bounded source-text repair could not resolve every omission; retry only the affected pages."
                    if page_scoped
                    else "Page anchors remain inconsistent after deterministic repair; rerun source conversion."
                ),
                "reconvert_issue_codes": sorted(persistent),
                "autofix_issue_codes": autofix_codes,
                "issue_actions": issue_actions,
            }
        )
    else:
        retry_marker_codes = persistent & {
            "conversion_retry_math_text",
            "conversion_retry_equation",
        }
        for row in issue_actions:
            code = str(row.get("code") or "").strip().lower()
            if code in retry_marker_codes:
                row.update(
                    {
                        "action": "reconvert",
                        "safe": False,
                        "scope": "document",
                        "speed_mode": "normal",
                        "reason": "An unresolved conversion retry requires the source PDF to be restored and reconverted.",
                        "strategies": ["source_reconversion"],
                    }
                )
            elif code in persistent:
                row.update(
                    {
                        "action": "review",
                        "scope": "manual",
                        "speed_mode": "",
                        "reason": "Page anchors remain inconsistent, but the source PDF is unavailable.",
                        "strategies": [],
                    }
                )
        manual_codes = persistent - retry_marker_codes
        review_codes = list(plan.get("review_issue_codes") or []) + sorted(manual_codes)
        if retry_marker_codes:
            plan.update(
                {
                    "action": "reconvert",
                    "scope": "document",
                    "speed_mode": "normal",
                    "no_llm": False,
                    "replace": True,
                    "md_autofix_first": bool(autofix_codes),
                    "reason": "Unresolved conversion retries remain; restore the source PDF and rerun source conversion.",
                    "reconvert_issue_codes": sorted(retry_marker_codes),
                    "autofix_issue_codes": autofix_codes,
                    "review_issue_codes": list(dict.fromkeys(str(code) for code in review_codes)),
                    "issue_actions": issue_actions,
                }
            )
        else:
            plan.update(
                {
                    "action": "review",
                    "scope": "manual",
                    "speed_mode": "",
                    "no_llm": False,
                    "replace": False,
                    "md_autofix_first": bool(autofix_codes),
                    "reason": "Page anchors need review because the source PDF is unavailable.",
                    "reconvert_issue_codes": [],
                    "autofix_issue_codes": autofix_codes,
                    "review_issue_codes": list(dict.fromkeys(str(code) for code in review_codes)),
                    "issue_actions": issue_actions,
                }
            )
    return plan
