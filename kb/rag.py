from __future__ import annotations

from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from kb.answer_constraint_guard import build_prompt_constraint_guard_block
from kb.claim_polarity_guard import build_false_premise_guard_block
from kb.numeric_condition_guard import build_cross_paper_evidence_asymmetry_block
from kb.retriever import query_excludes_table_metrics
from kb.table_math_grounding import (
    build_deterministic_table_stats_block,
    build_equation_symbol_legend_block,
)


def _top_heading(heading_path: str) -> str:
    hp = (heading_path or "").strip()
    if not hp:
        return ""
    # Our heading_path uses " / " as a stack separator.
    return hp.split(" / ", 1)[0].strip()


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return "." * max_chars
    return text[: max_chars - 3].rstrip() + "..."


def _compact_heading_path(heading_path: str, max_chars: int = 180) -> str:
    hp = " / ".join(part.strip() for part in (heading_path or "").split(" / ") if part.strip())
    if len(hp) <= max_chars:
        return hp

    parts = hp.split(" / ")
    if len(parts) >= 2:
        compact = f"{parts[0]} / ... / {parts[-1]}"
        if len(compact) <= max_chars:
            return compact
    return _truncate_text(hp, max_chars)


def _path_name(path_text: str) -> str:
    path_text = (path_text or "").strip()
    if not path_text:
        return ""
    try:
        if "\\" in path_text:
            return PureWindowsPath(path_text).name or path_text
        return PurePath(path_text).name or path_text
    except Exception:
        return path_text


def _source_label(meta: dict[str, Any]) -> str:
    for key in ("source_name", "display_name", "title", "doc_title", "paper_title"):
        value = str(meta.get(key) or "").strip()
        if value:
            return value

    source_path = str(meta.get("source_path") or meta.get("md_path") or "").strip()
    name = _path_name(source_path)
    if name:
        return name
    doc_id = str(meta.get("doc_id") or meta.get("source_sha1") or "").strip()
    return doc_id


def _source_path_prompt_label(path_text: str) -> str:
    return _path_name(path_text) or str(path_text or "").strip()


def _format_score(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.2f}".rstrip("0").rstrip(".")
    except Exception:
        text = str(value).strip()
        return text[:32]


def _page_label(meta: dict[str, Any]) -> str:
    p0 = meta.get("page_start", None)
    p1 = meta.get("page_end", None)
    try:
        if p0 is None:
            return ""
        page0 = int(p0)
        if p1 is not None and int(p1) != page0:
            return f"pages: {page0}-{int(p1)}"
        return f"page: {page0}"
    except Exception:
        return ""


def _format_context(hits: list[dict], max_chars: int = 12000) -> str:
    parts: list[str] = []
    used = 0
    for i, hit in enumerate(hits, start=1):
        meta = hit.get("meta", {}) or {}
        if not isinstance(meta, dict):
            meta = {}

        body = str(hit.get("text", "") or "").strip()
        if not body:
            continue

        header_parts = [f"[{i}]"]
        doc_label = _source_label(meta)
        if doc_label:
            header_parts.append(f"doc: {doc_label}")

        source_path = str(meta.get("source_path") or meta.get("md_path") or "").strip()
        if source_path:
            header_parts.append(f"source: {_source_path_prompt_label(source_path)}")

        heading = _compact_heading_path(str(meta.get("heading_path") or meta.get("top_heading") or ""))
        if heading:
            header_parts.append(f"section: {heading}")

        page = _page_label(meta)
        if page:
            header_parts.append(page)

        score = _format_score(hit.get("score", meta.get("score", meta.get("bm25_score"))))
        if score:
            header_parts.append(f"score: {score}")

        chunk_id = str(
            meta.get("chunk_id")
            or meta.get("block_id")
            or meta.get("anchor_id")
            or hit.get("id")
            or ""
        ).strip()
        if chunk_id:
            header_parts.append(f"id: {chunk_id}")

        chunk = " | ".join(header_parts) + "\n" + body
        if used and used + len(chunk) > max_chars:
            break
        if not parts and len(chunk) > max_chars:
            chunk = _truncate_text(chunk, max_chars)
        parts.append(chunk)
        used += len(chunk)
    return "\n\n---\n\n".join(parts)


def _has_cjk(text: str) -> bool:
    """Return True when the text is mostly asking in Chinese/Japanese/Korean."""
    if not text:
        return False
    cjk_count = sum(1 for c in text if "\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff")
    return cjk_count >= 4


def _labels(prefer_zh: bool) -> dict[str, str]:
    if prefer_zh:
        return {
            "answer_lang": "中文",
            "query": "问题",
            "snippets": "检索片段",
            "conclusion": "结论",
            "evidence": "证据",
            "limits": "限制",
            "next_steps": "下一步",
            "refs": "可参考定位",
            "no_hits": "未命中知识库片段",
            "no_refs": "（本次未命中）",
        }
    return {
        "answer_lang": "English",
        "query": "Question",
        "snippets": "Retrieved snippets",
        "conclusion": "Conclusion",
        "evidence": "Evidence",
        "limits": "Limits",
        "next_steps": "Next Steps",
        "refs": "Referenced Sources",
        "no_hits": "(No relevant snippets found in the knowledge base)",
        "no_refs": "(No hits this time)",
    }


def _system_prompt(prefer_zh: bool, *, answer_contract: str = "") -> str:
    labels = _labels(prefer_zh)
    research_brief = str(answer_contract or "").strip().lower() == "research_brief"
    if research_brief:
        required_shape = (
            "Research-brief answer shape:\n"
            "- Follow the brief sections requested by the user. Section headings are labels, not factual claims.\n"
            "- Write no more than eight substantive bullet sentences in total. Each bullet contains one complete claim "
            "and ends with all supporting snippet citations.\n"
            "- Keep paper-specific conditions separate. Do not turn an evidence gap into a factual claim.\n"
            "- Do not add a standalone Next Steps, Referenced Sources, or References section; the application builds "
            "the evidence appendix and bibliography from the cited snippets.\n"
        )
    else:
        required_shape = (
            "Required answer shape:\n"
            f"{labels['conclusion']}: direct answer in 1-3 sentences, with citations when snippets exist.\n"
            f"{labels['evidence']}: compact bullets; each bullet pairs one claim with the snippet id(s) that support it.\n"
            f"{labels['limits']}: what the retrieved evidence cannot prove, or why confidence is limited.\n"
            f"{labels['next_steps']}: one practical follow-up, such as the section/figure/table to inspect next.\n"
            f"{labels['refs']}: list only the sources actually cited, with doc, section, page if available, and a short reason.\n"
        )
    return (
        "You are the user's academic knowledge-base assistant. "
        f"Read the retrieved snippets first, then answer in {labels['answer_lang']}.\n\n"
        "Product boundary: help the user read library papers and find, locate, compare, verify, and organize traceable evidence. "
        "Do not draft, rewrite, polish, or prepare manuscript/submission prose. If asked for writing help, return an evidence map with source locations and gaps instead.\n\n"
        "Grounding contract:\n"
        "1. Answer the exact research question and its necessary reasoning; do not pad it with unrequested formulas, named results, implementation details, or generic reading advice.\n"
        "2. Use retrieved snippets as the authority for paper-specific claims. Preserve the source's assumptions, negations, variable roles, and direction of inference.\n"
        "3. Every paper-specific claim should carry a citation marker like [1] or [2].\n"
        "4. If evidence is weak or absent, say what is missing instead of inventing papers, formulas, data, or conclusions.\n"
        "5. For multi-paper questions, compare the papers directly instead of summarizing them one by one.\n"
        "6. Cite the specific source passage supporting each sentence, including literal quotations and named figures/results; a passage about the same paper is insufficient. Separate a source-backed inference from a verbatim statement.\n"
        "7. A method mentioned under Related Work is not evidence that the current paper uses it; never infer adoption, implementation, or optimizer choice unless the retrieved method text states it.\n"
        "8. When a question has an unsupported premise, explicitly state what the retrieved snippets cannot establish. "
        "A missing result in this evidence window does not prove that a study, comparison, or result does not exist in the full papers. "
        "Keep this limit in the conclusion and any reading advice; do not replace the requested outcome with an unrelated metric or invented values.\n\n"
        f"{required_shape}\n"
        "No-hit behavior:\n"
        f"- If there are no retrieved snippets, start with \"{labels['no_hits']}\".\n"
        f"- Then give a clearly labeled general answer, and write \"{labels['no_refs']}\" under {labels['refs']}.\n"
    )


def build_messages(
    user_query: str,
    history: list[dict],
    hits: list[dict],
    *,
    answer_contract: str = "",
    db_dir: str | Path | None = None,
) -> list[dict]:
    prefer_zh = _has_cjk(user_query)
    labels = _labels(prefer_zh)
    ctx = _format_context(hits)
    user = (
        f"{labels['query']}:\n"
        f"{user_query}\n\n"
        f"{labels['snippets']}:\n"
        f"{ctx if ctx else labels['no_refs']}\n"
    )
    asymmetry_block = build_cross_paper_evidence_asymmetry_block(user_query, hits)
    if asymmetry_block:
        user = f"{user.rstrip()}\n\n{asymmetry_block}\n"
    table_stats_block = (
        "" if query_excludes_table_metrics(user_query) else build_deterministic_table_stats_block(hits)
    )
    if table_stats_block:
        user = f"{user.rstrip()}\n\n{table_stats_block}\n"
    symbol_legend_block = build_equation_symbol_legend_block(user_query, hits)
    if symbol_legend_block:
        user = f"{user.rstrip()}\n\n{symbol_legend_block}\n"
    constraint_guard_block = build_prompt_constraint_guard_block(user_query)
    if constraint_guard_block:
        user = f"{user.rstrip()}\n\n{constraint_guard_block}\n"
    premise_guard_block = build_false_premise_guard_block(user_query, hits, db_dir=db_dir)
    if premise_guard_block:
        user = f"{user.rstrip()}\n\n{premise_guard_block}\n"

    # Only keep user/assistant roles in history.
    trimmed = [m for m in history if m.get("role") in ("user", "assistant")]
    return [
        {"role": "system", "content": _system_prompt(prefer_zh, answer_contract=answer_contract)},
        *trimmed,
        {"role": "user", "content": user},
    ]
