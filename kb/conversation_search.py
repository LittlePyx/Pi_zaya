from __future__ import annotations

import re
import sqlite3
from pathlib import PurePath
from typing import Any
import unicodedata


_INTERNAL_MARKER_RE = re.compile(
    r"\[\[\s*(?:CITE|SUPPORT)\s*:[^\]]+\]\]",
    flags=re.IGNORECASE,
)
_UNICODE_HYPHENS_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_LIVE_TASK_PREFIX = "__KB_LIVE_TASK__:"


def normalize_conversation_search_surface(value: object) -> str:
    text = str(value or "")
    if not text:
        return ""
    if text.isascii():
        return text.lower()
    norm = unicodedata.normalize("NFKC", text)
    norm = _UNICODE_HYPHENS_RE.sub("-", norm)
    return norm.lower()


def _normalize_search_display_text(value: object) -> str:
    text = str(value or "")
    if not text or text.isascii():
        return text
    norm = unicodedata.normalize("NFKC", text)
    return _UNICODE_HYPHENS_RE.sub("-", norm)


def _normalize_query_terms(query: object, *, max_terms: int = 6) -> list[str]:
    raw = normalize_conversation_search_surface(query).strip()
    if not raw:
        return []
    parts = [part.strip() for part in raw.split() if part.strip()]
    deduped: list[str] = []
    for part in parts:
        if part not in deduped:
            deduped.append(part[:80])
        if len(deduped) >= max_terms:
            break
    return deduped


def _clean_source_display_name(bound_source_name: str, bound_source_path: str) -> str:
    name = str(bound_source_name or "").strip()
    if name:
        return name
    raw_path = str(bound_source_path or "").strip()
    if not raw_path:
        return ""
    normalized = raw_path.replace("\\", "/")
    return PurePath(normalized).name or raw_path


def _extract_centered_snippet(text: str, terms: list[str], *, radius: int = 68, max_len: int = 160) -> str:
    cleaned = _INTERNAL_MARKER_RE.sub("", _normalize_search_display_text(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    lower = cleaned.lower()
    first_pos = -1
    matched_len = 0
    for term in terms:
        pos = lower.find(term)
        if pos >= 0 and (first_pos < 0 or pos < first_pos):
            first_pos = pos
            matched_len = len(term)
    if first_pos < 0:
        return cleaned[:max_len] + ("…" if len(cleaned) > max_len else "")
    start = max(0, first_pos - radius)
    end = min(len(cleaned), max(first_pos + matched_len + radius, start + max_len))
    snippet = cleaned[start:end].strip()
    if start > 0:
        snippet = f"…{snippet}"
    if end < len(cleaned):
        snippet = f"{snippet}…"
    return snippet


def search_conversations_in_conn(
    conn: sqlite3.Connection,
    query: str,
    *,
    project_id: str | None = None,
    include_archived: bool = True,
    limit: int = 20,
) -> list[dict[str, Any]]:
    terms = _normalize_query_terms(query)
    if not terms:
        return []

    conn.create_function("kb_search_norm", 1, normalize_conversation_search_surface)

    target_limit = max(1, min(50, int(limit or 20)))
    project_filter_sql = ""
    project_params: list[Any] = []
    if project_id is not None:
        clean_pid = str(project_id).strip()
        if clean_pid:
            project_filter_sql = " AND c.project_id = ? "
            project_params.append(clean_pid)

    archive_filter_sql = "" if include_archived else " AND COALESCE(c.archived, 0) = 0 "

    project_names: dict[str, str] = {}
    try:
        for row in conn.execute("SELECT id, name FROM projects").fetchall():
            pid = str(row["id"] or "").strip()
            if pid:
                project_names[pid] = str(row["name"] or "").strip()
    except sqlite3.Error:
        project_names = {}

    best_by_conv: dict[str, dict[str, Any]] = {}

    def _upsert_hit(
        conv_row: sqlite3.Row | dict[str, Any],
        *,
        match_scope: str,
        rank_weight: int,
        snippet: str,
        matched_message_id: int | None = None,
        matched_role: str = "",
    ) -> None:
        cid = str(conv_row["id"] or "").strip()
        if not cid:
            return
        existing = best_by_conv.get(cid)
        if existing is not None and int(existing["_rank_weight"]) >= rank_weight:
            return
        pid = conv_row["project_id"]
        pid_str = str(pid).strip() if pid is not None and str(pid).strip() else None
        source_display = _clean_source_display_name(
            str(conv_row["bound_source_name"] or ""),
            str(conv_row["bound_source_path"] or ""),
        )
        best_by_conv[cid] = {
            "conversation_id": cid,
            "title": str(conv_row["title"] or "").strip(),
            "project_id": pid_str,
            "project_name": project_names.get(pid_str or "", ""),
            "updated_at": float(conv_row["updated_at"] or 0.0),
            "archived": bool(int(conv_row["archived"] or 0)),
            "mode": str(conv_row["mode"] or "normal"),
            "bound_source_name": source_display,
            "match_scope": match_scope,
            "matched_message_id": int(matched_message_id) if matched_message_id else None,
            "matched_role": str(matched_role or "").strip(),
            "snippet": snippet,
            "_rank_weight": rank_weight,
        }

    # 1) Title and bound-paper metadata matches
    title_clauses = " AND ".join("INSTR(kb_search_norm(c.title), ?) > 0" for _ in terms)
    source_clauses = " AND ".join(
        "INSTR(kb_search_norm(COALESCE(c.bound_source_name, '') || ' ' || COALESCE(c.bound_source_path, '')), ?) > 0"
        for _ in terms
    )
    conv_sql = (
        "SELECT c.id, c.title, c.updated_at, c.project_id, "
        "COALESCE(c.archived, 0) AS archived, "
        "COALESCE(c.mode, 'normal') AS mode, "
        "COALESCE(c.bound_source_path, '') AS bound_source_path, "
        "COALESCE(c.bound_source_name, '') AS bound_source_name "
        "FROM conversations c "
        f"WHERE (({title_clauses}) OR ({source_clauses})) "
        f"{project_filter_sql}{archive_filter_sql}"
        "ORDER BY c.updated_at DESC LIMIT ?"
    )
    conv_rows = conn.execute(
        conv_sql,
        [*terms, *terms, *project_params, target_limit * 2],
    ).fetchall()
    for row in conv_rows:
        title_lower = normalize_conversation_search_surface(row["title"])
        source_display = _clean_source_display_name(
            str(row["bound_source_name"] or ""),
            str(row["bound_source_path"] or ""),
        )
        if all(term in title_lower for term in terms):
            _upsert_hit(
                row,
                match_scope="title",
                rank_weight=3,
                snippet=_extract_centered_snippet(source_display or str(row["title"] or ""), terms),
            )
        else:
            _upsert_hit(
                row,
                match_scope="source",
                rank_weight=2,
                snippet=_extract_centered_snippet(source_display, terms),
            )

    # 2) Historical message content matches (most recent messages first, bounded scan)
    msg_clauses = " AND ".join("INSTR(kb_search_norm(m.content), ?) > 0" for _ in terms)
    msg_sql = (
        "SELECT m.id AS msg_id, m.conv_id AS id, m.role, m.content, "
        "c.title, c.updated_at, c.project_id, "
        "COALESCE(c.archived, 0) AS archived, "
        "COALESCE(c.mode, 'normal') AS mode, "
        "COALESCE(c.bound_source_path, '') AS bound_source_path, "
        "COALESCE(c.bound_source_name, '') AS bound_source_name "
        "FROM messages m "
        "JOIN conversations c ON c.id = m.conv_id "
        f"WHERE ({msg_clauses}) "
        "AND SUBSTR(m.content, 1, 17) != ? "
        f"{project_filter_sql}{archive_filter_sql}"
        "ORDER BY m.id DESC LIMIT ?"
    )
    msg_rows = conn.execute(
        msg_sql,
        [*terms, _LIVE_TASK_PREFIX, *project_params, max(80, target_limit * 6)],
    ).fetchall()
    for row in msg_rows:
        snippet = _extract_centered_snippet(str(row["content"] or ""), terms)
        if not snippet:
            continue
        _upsert_hit(
            row,
            match_scope="message",
            rank_weight=1,
            snippet=snippet,
            matched_message_id=int(row["msg_id"] or 0) or None,
            matched_role=str(row["role"] or ""),
        )

    ranked = sorted(
        best_by_conv.values(),
        key=lambda item: (int(item["_rank_weight"]), float(item["updated_at"])),
        reverse=True,
    )[:target_limit]
    for item in ranked:
        item.pop("_rank_weight", None)
    return ranked
