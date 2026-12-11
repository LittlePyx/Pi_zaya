from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .source_policy import source_policy_from_gate
from .types import (
    EvidenceMatrixRow,
    EvidenceStatus,
    QuestionType,
    ResearchRun,
    ResearchRunStatus,
    ResearchSubtask,
    SourcePolicy,
)


_LIMITATION_RE = re.compile(
    r"\b(limitations?|challenges?|weakness(?:es)?|failure|fails?|bottlenecks?|future\s+work|open\s+problem)\b|"
    r"(?:局限|瓶颈|缺点|不足|挑战|退化|困难|限制)",
    flags=re.IGNORECASE,
)
_EXPERIMENT_RE = re.compile(
    r"\b(experiments?|results?|datasets?|ablation|metrics?|benchmark|evaluation|psnr|ssim|outperform|achieve|figure|table)\b|"
    r"(?:实验|结果|数据集|指标|对比|优于|提升)",
    flags=re.IGNORECASE,
)
_METHOD_RE = re.compile(
    r"\b(propose|present|introduce|design|develop|formulate|represent|architecture|network|framework|algorithm|model|strategy|paradigm)\b|"
    r"(?:提出|设计|构建|采用|表示|框架|网络|算法|模型)",
    flags=re.IGNORECASE,
)
_DEGENERATE_LABEL_ONLY_RE = re.compile(
    r"^(?:table|tab\.|figure|fig\.|equation|eq\.|section|sec\.)\s*[A-Za-z0-9.\-()]+\.?$",
    flags=re.IGNORECASE,
)


def _sanitize_evidence_text(value: Any) -> str:
    raw = str(value or "")
    if not raw:
        return ""
    raw = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", raw)
    raw = re.sub(r"\[Source\s+passage\s+\d+\s*:[^\]]*\]", " ", raw, flags=re.IGNORECASE)
    raw = re.sub(r"<!--[^>]*-->", " ", raw)
    raw = re.sub(r"^\s*\*\*(?:Figure|Fig\.|Table)\s*\d+[.:]?\*\*\s*", "", raw, flags=re.IGNORECASE)
    return " ".join(raw.split()).strip()


def _clean_paper_display_name(raw_name: str) -> str:
    s = str(raw_name or "").strip()
    if not s:
        return ""
    s = re.sub(r"\.(?:en|zh)\.md$", ".pdf", s, flags=re.IGNORECASE)
    s = re.sub(r"\.md$", ".pdf", s, flags=re.IGNORECASE)
    return s


def _clip(value: Any, limit: int = 220) -> str:
    if isinstance(value, (list, tuple, set)):
        value = " / ".join(str(item or "").strip() for item in value if str(item or "").strip())
    text = " ".join(str(value or "").split()).strip()
    return text[: max(20, int(limit or 220))]


def _research_run_id(
    query: str,
    *,
    question_type: QuestionType,
    hits: list[dict[str, Any]],
    scope_context: dict[str, Any] | None,
) -> str:
    context = scope_context or {}
    explicit = str(context.get("research_run_id") or "").strip().lower()
    if re.fullmatch(r"rr_[a-z0-9_-]{8,64}", explicit):
        return explicit
    runtime_identity = str(context.get("trace_id") or context.get("task_id") or "").strip()
    if runtime_identity:
        digest = hashlib.sha1(f"runtime|{runtime_identity}".encode("utf-8", errors="ignore")).hexdigest()[:16]
        return f"rr_{digest}"

    evidence_identity: list[str] = []
    for hit in hits:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        text_digest = hashlib.sha1(
            str(hit.get("text") or "").strip()[:1200].encode("utf-8", errors="ignore")
        ).hexdigest()[:10]
        evidence_identity.append(
            "|".join(
                [
                    str(meta.get("source_path") or meta.get("source_name") or "").strip(),
                    str(meta.get("block_id") or "").strip(),
                    str(meta.get("anchor_id") or meta.get("anchor") or "").strip(),
                    text_digest,
                ]
            )
        )
    run_seed = "|".join(
        [
            str(query or "").strip(),
            str(question_type),
            str(context.get("query_scope") or ""),
            *sorted(evidence_identity),
        ]
    )
    return f"rr_{hashlib.sha1(run_seed.encode('utf-8', errors='ignore')).hexdigest()[:16]}"


def _meta(hit: dict[str, Any]) -> dict[str, Any]:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    return meta if isinstance(meta, dict) else {}


def _source_name(hit: dict[str, Any]) -> str:
    meta = _meta(hit)
    source_path = str(meta.get("source_path") or "").strip()
    raw = (
        str(meta.get("display_name") or meta.get("source_name") or meta.get("title") or "").strip()
        or Path(source_path).name
        or str(hit.get("id") or "").strip()
    )
    return _clean_paper_display_name(raw)


def _source_path(hit: dict[str, Any]) -> str:
    return str(_meta(hit).get("source_path") or "").strip()


def _heading(hit: dict[str, Any]) -> str:
    meta = _meta(hit)
    return str(meta.get("heading_path") or meta.get("top_heading") or "").strip()


def _meaningful_sentences(value: Any, *, max_len: int = 240) -> list[str]:
    cleaned = _sanitize_evidence_text(value)
    if not cleaned:
        return []
    out: list[str] = []
    for part in re.split(r"(?<=[.!?。！？])\s+", cleaned):
        s = _clip(part, limit=max_len)
        if not s or _DEGENERATE_LABEL_ONLY_RE.match(s) or len(s) < 10:
            continue
        out.append(s)
    if not out:
        fallback = _clip(cleaned, limit=max_len)
        if fallback and not _DEGENERATE_LABEL_ONLY_RE.match(fallback):
            out.append(fallback)
    return out


def _first_sentence(value: Any, limit: int = 220) -> str:
    sents = _meaningful_sentences(value, max_len=limit)
    return sents[0] if sents else ""


def infer_source_policy(
    *,
    hits: list[dict[str, Any]],
    agent_notes: dict[str, Any] | None,
) -> SourcePolicy:
    return source_policy_from_gate(agent_notes, has_hits=bool(hits))


def _support_status(has_quote: bool, verification_status: EvidenceStatus) -> EvidenceStatus:
    if verification_status == "grounded" and has_quote:
        return "grounded"
    if has_quote:
        return "needs_review"
    return "insufficient"


def _comparison_rows(
    comparisons: list[dict[str, Any]],
    *,
    verification_status: EvidenceStatus,
) -> list[EvidenceMatrixRow]:
    rows: list[EvidenceMatrixRow] = []
    for idx, item in enumerate(comparisons[:8], start=1):
        if not isinstance(item, dict):
            continue
        evidence = item.get("evidence") if isinstance(item.get("evidence"), list) else []
        first_evidence = evidence[0] if evidence and isinstance(evidence[0], dict) else {}
        quote = _clip(first_evidence.get("text_preview") or first_evidence.get("evidence_preview") or "", 240)
        source_name = str(item.get("source_name") or item.get("paper") or "").strip()
        rows.append(
            EvidenceMatrixRow(
                paper=str(item.get("paper") or source_name or "Source").strip(),
                source_name=source_name,
                source_path=str(item.get("source_path") or "").strip(),
                method=_clip(item.get("method"), 180),
                dataset_or_experiment=_clip(first_evidence.get("heading_path") or item.get("supporting_headings"), 160),
                key_result=_clip(item.get("relation_to_question"), 180),
                limitation=_clip(item.get("limitation"), 180),
                evidence_quote=quote,
                citation=f"[{idx}]",
                heading_path=_clip(first_evidence.get("heading_path") or "", 180),
                support_status=_support_status(bool(quote), verification_status),
            )
        )
    return rows


def _hit_rows(
    hits: list[dict[str, Any]],
    *,
    verification_status: EvidenceStatus,
) -> list[EvidenceMatrixRow]:
    grouped: list[tuple[str, str, list[dict[str, Any]]]] = []
    index_by_key: dict[str, int] = {}
    for hit in hits[:24]:
        if not isinstance(hit, dict):
            continue
        source = _source_name(hit)
        path = _source_path(hit)
        key = (path or source).casefold()
        if not key:
            continue
        if key not in index_by_key:
            if len(grouped) >= 8:
                continue
            index_by_key[key] = len(grouped)
            grouped.append((source, path, [hit]))
        else:
            grouped[index_by_key[key]][2].append(hit)

    rows: list[EvidenceMatrixRow] = []
    for source, path, paper_hits in grouped:
        primary_heading = ""
        experiment_heading = ""
        all_sents: list[tuple[str, str]] = []
        for h in paper_hits:
            hd = _heading(h)
            if not primary_heading and hd:
                primary_heading = hd
            txt = str(h.get("text") or "")
            if not experiment_heading and hd and _EXPERIMENT_RE.search(f"{hd} {txt}"):
                experiment_heading = hd
            for sent in _meaningful_sentences(txt, max_len=240):
                if all(sent != prev for prev, _ in all_sents):
                    all_sents.append((sent, hd))

        method_sent = next((s for s, hd in all_sents if _METHOD_RE.search(f"{hd} {s}")), "")
        result_sent = next(
            (s for s, hd in all_sents if s != method_sent and _EXPERIMENT_RE.search(f"{hd} {s}")),
            "",
        )
        limitation_sent = next((s for s, _ in all_sents if _LIMITATION_RE.search(s)), "")
        quote = all_sents[0][0] if all_sents else ""
        if not method_sent and quote and not result_sent:
            method_sent = quote
        if not result_sent:
            result_sent = next((s for s, _ in all_sents if s != method_sent), "")

        rows.append(
            EvidenceMatrixRow(
                paper=source or "Source",
                source_name=source,
                source_path=path,
                method=_clip(method_sent, 180) if method_sent else "",
                dataset_or_experiment=_clip(experiment_heading or primary_heading, 160),
                key_result=_clip(result_sent, 180) if result_sent else "",
                limitation=_clip(limitation_sent, 160) if limitation_sent else "",
                evidence_quote=_clip(quote, 260) if quote else "",
                citation=f"[{len(rows) + 1}]",
                heading_path=primary_heading,
                support_status=_support_status(bool(quote), verification_status),
            )
        )
    return rows


def build_evidence_matrix(
    *,
    hits: list[dict[str, Any]],
    agent_notes: dict[str, Any] | None = None,
    verification_status: EvidenceStatus = "needs_review",
) -> list[EvidenceMatrixRow]:
    local_hits = [hit for hit in list(hits or []) if isinstance(hit, dict)]
    comparisons = []
    if isinstance(agent_notes, dict) and isinstance(agent_notes.get("comparisons"), list):
        comparisons = [item for item in list(agent_notes.get("comparisons") or []) if isinstance(item, dict)]
    return _comparison_rows(comparisons, verification_status=verification_status) if comparisons else _hit_rows(
        local_hits,
        verification_status=verification_status,
    )


def _subtasks(
    *,
    question_type: QuestionType,
    hits: list[dict[str, Any]],
    agent_notes: dict[str, Any] | None,
    verification_status: EvidenceStatus,
) -> list[ResearchSubtask]:
    tasks = [
        ResearchSubtask(
            goal="Classify task and apply the selected research scope.",
            status="done",
            tool="planner",
            observation=f"Planned {question_type}.",
        ),
        ResearchSubtask(
            goal="Retrieve local evidence from the indexed library.",
            status="done" if hits else "skipped",
            tool="retrieve_evidence",
            observation=f"{len(hits)} usable local evidence hit(s).",
        ),
    ]
    if question_type == "multi_paper_comparison":
        tasks.append(
            ResearchSubtask(
                goal="Extract per-paper method, result, limitation, and evidence cells.",
                status="done" if isinstance((agent_notes or {}).get("comparisons"), list) or hits else "skipped",
                tool="compare_papers",
                observation="Prepared comparison-oriented evidence matrix rows.",
            )
        )
    elif question_type == "reference_followup":
        tasks.append(
            ResearchSubtask(
                goal="Resolve upstream references from retrieved citing-paper evidence.",
                status="done" if isinstance((agent_notes or {}).get("references"), list) else "skipped",
                tool="retrieve_references",
                observation="Reference evidence is available when local bibliography entries resolve.",
            )
        )
    elif question_type == "reading_guide":
        tasks.append(
            ResearchSubtask(
                goal="Convert retrieved sections into reading waypoints.",
                status="done" if isinstance((agent_notes or {}).get("guide"), list) else "skipped",
                tool="build_reading_guide",
                observation="Reading waypoints are available when section evidence is retrieved.",
            )
        )
    tasks.append(
        ResearchSubtask(
            goal="Verify local citation support and disclose non-local context.",
            status="done" if verification_status != "not_applicable" else "skipped",
            tool="verify_answer_citations",
            observation=f"Verification status: {verification_status}.",
        )
    )
    return tasks


def build_research_run(
    query: str,
    *,
    question_type: QuestionType,
    hits: list[dict[str, Any]],
    agent_notes: dict[str, Any] | None = None,
    scope_context: dict[str, Any] | None = None,
    verification_status: EvidenceStatus = "insufficient",
    failed: bool = False,
    status: ResearchRunStatus | None = None,
) -> ResearchRun:
    local_hits = [hit for hit in list(hits or []) if isinstance(hit, dict)]
    matrix = build_evidence_matrix(
        hits=local_hits,
        agent_notes=agent_notes,
        verification_status=verification_status,
    )
    source_policy = infer_source_policy(hits=local_hits, agent_notes=agent_notes)
    subtasks = _subtasks(
        question_type=question_type,
        hits=local_hits,
        agent_notes=agent_notes,
        verification_status=verification_status,
    )
    run_id = _research_run_id(
        query,
        question_type=question_type,
        hits=local_hits,
        scope_context=scope_context,
    )
    run_status = status or ("failed" if failed else "verified")
    metrics = {
        "subtask_count": len(subtasks),
        "evidence_matrix_rows": len(matrix),
        "source_count": len({row.source_path or row.source_name for row in matrix if row.source_path or row.source_name}),
        "local_evidence_hit_count": len(local_hits),
    }
    return ResearchRun(
        run_id=run_id,
        status=run_status,
        source_policy=source_policy,
        query_scope=str((scope_context or {}).get("query_scope") or ""),
        question=_clip(query, 500),
        subtasks=subtasks,
        evidence_matrix=matrix,
        metrics=metrics,
    )
