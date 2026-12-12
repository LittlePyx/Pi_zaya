from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import is_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import quote, unquote

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.chat_render import enrich_messages_with_reference_render
from api.contracts.research_agent import ResearchAgentRequest, ResearchAgentResponse
from api.deps import get_chat_store, get_settings, load_prefs
from api.internal_access import require_management_api
from api.rate_limit import require_generation_rate_limit
from api.upload_limits import (
    is_probably_pdf,
    max_chat_upload_files,
    max_image_upload_bytes,
    max_pdf_upload_bytes,
    read_upload_limited,
)
from api.routers.library import (
    _md_dir,
    _pdf_dir,
    auto_rename_saved_pdf_in_library,
    quick_ingest_pdf,
    refine_pdf_with_full_llm_replace,
    save_pdf_to_library,
)
from kb.file_ops import _path_exists
from kb.agent.runner import run_research_agent
from kb.agent.schema import validate_agent_trace
from kb.agent.source_summary import build_agent_source_summary
from kb.generation_agent_finalize_runtime import _gen_compact_agent_trace
from kb.maintenance import create_auto_snapshot
from kb.paper_guide_provenance import _resolve_paper_guide_md_path
from kb.path_safety import (
    ROOT_RELATIVE_FILE_ID_PREFIX,
    clean_file_source_path_input,
    image_ext_for_mime,
    path_is_within_roots,
    reference_source_roots,
    resolve_existing_file_under_roots,
    resolve_root_relative_file_id,
    resolve_verified_image_file_under_roots,
    resolve_verified_pdf_file_under_roots,
    resolved_path,
    sniff_image_ext,
    unique_resolved_roots,
    verified_image_bytes_mime,
)
from kb.pdf_tools import ensure_dir
from kb.library_store import LibraryStore
from kb.reader_session_store import ReaderSessionStore
from kb.research_note import research_note_docx, research_note_filename
from kb.research_note_bibtex import (
    build_research_note_bibtex,
    compose_research_note_markdown_with_sources,
    research_note_bibtex_filename,
)
from kb.research_note_evidence import (
    RESEARCH_NOTE_EVIDENCE_MAINTENANCE_VERSION,
    RESEARCH_NOTE_EVIDENCE_SYSTEM_RETRY_REASONS,
    RESEARCH_NOTE_EVIDENCE_SYSTEM_TERMINAL_REASONS,
    auto_resolve_research_note_source_state,
    build_research_note_evidence_context,
    capture_research_note_source_context_baseline,
    record_research_note_source_baseline_check,
    repair_research_note_source_state,
    research_note_evidence_maintenance_due,
    research_note_evidence_resolution_mode,
    research_note_source_path_matches,
    resolve_research_note_source_baseline_check,
    review_research_note_source_state,
    source_content_fingerprint,
)
from kb.task_runtime import (
    _gen_has_active_task_id,
    _is_live_assistant_text,
    _live_assistant_task_id,
    generation_interrupted_message,
    kickoff_paper_guide_prefetch,
)

# Backward-compatible import name for callers that used the router-local model.
ResearchAgentBody = ResearchAgentRequest

router = APIRouter(prefix="/api", tags=["chat"])

_CHAT_TITLE_MAX_CHARS = 240
_CHAT_PROJECT_NAME_MAX_CHARS = 120
_CHAT_MESSAGE_MAX_CHARS = 80_000
_CHAT_SOURCE_PATH_MAX_CHARS = 1_200
_CHAT_SOURCE_NAME_MAX_CHARS = 500
_CHAT_READER_TITLE_MAX_CHARS = 240
_CHAT_READER_CONVERSATION_ID_MAX_CHARS = 120
_CHAT_READER_PAYLOAD_MAX_JSON_CHARS = 120_000
_CHAT_STATE_MAX_JSON_CHARS = 160_000
_CHAT_CITATION_SHELF_MAX_ITEMS = 120
_CHAT_CITATION_SHELF_MAX_JSON_CHARS = 260_000
_CHAT_CITATION_SHELF_ITEM_MAX_JSON_CHARS = 40_000
_CHAT_RESEARCH_NOTE_MAX_CHARS = 160_000
_CHAT_RESEARCH_NOTE_SOURCE_STATE_MAX_JSON_CHARS = 240_000
_RESEARCH_NOTE_EVIDENCE_MAINTENANCE_LIMIT = 64
_RESEARCH_NOTE_EVIDENCE_MAINTENANCE_BUDGET_S = 3.0
_RESEARCH_NOTE_EVIDENCE_RETRY_DELAYS_S = (5.0, 30.0, 300.0, 3_600.0, 21_600.0)
_RESEARCH_NOTE_EVIDENCE_RETRY_ATTEMPT_LIMIT = len(_RESEARCH_NOTE_EVIDENCE_RETRY_DELAYS_S) + 1


def _research_note_evidence_system_issue_family(reason: str) -> str:
    normalized = str(reason or "").strip()
    if normalized in {"unavailable", "source_missing", "source_lost"}:
        return "missing"
    if normalized in {"conversion_pending", "verification_failed", "source_unreadable"}:
        return "unreadable"
    if normalized in {"source_changed_during_capture", "source_unstable"}:
        return "unstable"
    return ""


def _research_note_evidence_terminal_reason(reason: str) -> str:
    family = _research_note_evidence_system_issue_family(reason)
    if family == "missing":
        return "source_lost"
    if family == "unstable":
        return "source_unstable"
    return "source_unreadable"


def _bounded_json_size(value: Any, *, name: str, max_json_chars: int) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
    except Exception as exc:
        raise ValueError(f"{name} must be JSON serializable") from exc
    if len(encoded) > int(max_json_chars):
        raise ValueError(f"{name} is too large; max {int(max_json_chars)} JSON chars")
    return value


def _bounded_dict(value: Any, *, name: str, max_json_chars: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return _bounded_json_size(value, name=name, max_json_chars=max_json_chars)


def _bounded_dict_list(value: Any, *, name: str, max_items: int, max_json_chars: int) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    if len(value) > int(max_items):
        raise ValueError(f"{name} has too many items; max {int(max_items)}")
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{name} items must be objects")
    return _bounded_json_size(value, name=name, max_json_chars=max_json_chars)


def _dangerous_auto_snapshot(action: str, *, label: str = "", metadata: dict | None = None) -> dict:
    snapshot = create_auto_snapshot(
        get_settings(),
        action=action,
        label=label,
        metadata=metadata or {},
    )
    if bool(snapshot.get("block_operation")):
        detail = str(snapshot.get("error") or snapshot.get("reason") or "automatic backup failed")
        raise HTTPException(503, f"automatic backup failed before {action}: {detail}")
    return snapshot


class CreateConvBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field("新会话", max_length=_CHAT_TITLE_MAX_CHARS)
    project_id: str | None = Field(None, max_length=120)
    mode: str = Field("normal", max_length=40)
    bound_source_path: str = Field("", max_length=_CHAT_SOURCE_PATH_MAX_CHARS)
    bound_source_name: str = Field("", max_length=_CHAT_SOURCE_NAME_MAX_CHARS)
    bound_source_ready: bool = False


class CreateProjectBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field("未命名项目", max_length=_CHAT_PROJECT_NAME_MAX_CHARS)


class AppendMsgBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = Field("user", max_length=32)
    content: str = Field(..., max_length=_CHAT_MESSAGE_MAX_CHARS)


class LocalEvidenceTurnBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: str = Field(..., min_length=1, max_length=_CHAT_MESSAGE_MAX_CHARS)
    top_k: int = Field(6, ge=1, le=20)
    query_scope: str = Field("", max_length=40)
    prompt_context: dict[str, Any] | None = None
    source_lock_path: str = Field("", max_length=_CHAT_SOURCE_PATH_MAX_CHARS)
    source_lock_name: str = Field("", max_length=_CHAT_SOURCE_NAME_MAX_CHARS)

    @field_validator("prompt_context")
    @classmethod
    def _validate_prompt_context(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        return _bounded_dict(value, name="prompt_context", max_json_chars=_CHAT_STATE_MAX_JSON_CHARS)


class UpdateMsgBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content: str = Field(..., max_length=_CHAT_MESSAGE_MAX_CHARS)


class UpdateTitleBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(..., max_length=_CHAT_TITLE_MAX_CHARS)


class UpdateProjectBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    project_id: str | None = Field(None, max_length=120)


class ResearchNoteExportBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(..., min_length=1, max_length=_CHAT_TITLE_MAX_CHARS)
    content_markdown: str = Field(..., min_length=1, max_length=_CHAT_RESEARCH_NOTE_MAX_CHARS)
    source_state: dict[str, Any] = Field(default_factory=dict)
    include_sources_appendix: bool = False
    locale: str = Field("zh", max_length=16)

    @field_validator("title", "content_markdown")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        clean = str(value or "").replace("\x00", "").strip()
        if not clean:
            raise ValueError("value must not be blank")
        return clean

    @field_validator("source_state")
    @classmethod
    def _validate_export_source_state(cls, value: Any) -> dict[str, Any]:
        return _bounded_dict(
            value if value is not None else {},
            name="source_state",
            max_json_chars=_CHAT_RESEARCH_NOTE_SOURCE_STATE_MAX_JSON_CHARS,
        )


class ResearchNoteBibtexExportBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(..., min_length=1, max_length=_CHAT_TITLE_MAX_CHARS)
    source_state: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def _strip_bibtex_title(cls, value: str) -> str:
        clean = str(value or "").replace("\x00", "").strip()
        if not clean:
            raise ValueError("title must not be blank")
        return clean

    @field_validator("source_state")
    @classmethod
    def _validate_bibtex_source_state(cls, value: Any) -> dict[str, Any]:
        return _bounded_dict(
            value if value is not None else {},
            name="source_state",
            max_json_chars=_CHAT_RESEARCH_NOTE_SOURCE_STATE_MAX_JSON_CHARS,
        )


class ResearchNoteEvidenceContextBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_path: str = Field(..., min_length=1, max_length=_CHAT_SOURCE_PATH_MAX_CHARS)
    source_name: str = Field("", max_length=_CHAT_SOURCE_NAME_MAX_CHARS)
    heading_path: str = Field("", max_length=500)
    evidence_quote: str = Field("", max_length=12_000)
    block_id: str = Field("", max_length=160)
    anchor_id: str = Field("", max_length=160)
    anchor_kind: str = Field("", max_length=40)
    page_start: int | None = Field(None, ge=1, le=100_000)
    page_end: int | None = Field(None, ge=1, le=100_000)
    source_fingerprint: str = Field("", max_length=96)
    evidence_context_snapshot: dict[str, Any] | None = None

    @field_validator("source_path")
    @classmethod
    def _clean_evidence_context_source_path(cls, value: str) -> str:
        clean = str(value or "").replace("\x00", "").strip()
        if not clean:
            raise ValueError("source_path must not be blank")
        return clean

    @field_validator(
        "source_name",
        "heading_path",
        "evidence_quote",
        "block_id",
        "anchor_id",
        "anchor_kind",
        "source_fingerprint",
    )
    @classmethod
    def _clean_evidence_context_text(cls, value: str) -> str:
        return str(value or "").replace("\x00", "").strip()


class ResearchNoteEvidenceRepairBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_index: int = Field(..., ge=0, le=239)
    source_path: str = Field(..., min_length=1, max_length=_CHAT_SOURCE_PATH_MAX_CHARS)
    capture_id: str = Field("", max_length=160)
    old_block_id: str = Field("", max_length=160)
    old_anchor_id: str = Field("", max_length=160)
    old_evidence_quote: str = Field("", max_length=12_000)
    candidate_block_id: str = Field("", max_length=160)
    candidate_anchor_id: str = Field("", max_length=160)
    candidate_anchor_kind: str = Field("", max_length=40)
    candidate_evidence_quote: str = Field(..., min_length=1, max_length=12_000)
    source_fingerprint: str = Field(..., min_length=1, max_length=96)

    @field_validator(
        "source_path",
        "capture_id",
        "old_block_id",
        "old_anchor_id",
        "old_evidence_quote",
        "candidate_block_id",
        "candidate_anchor_id",
        "candidate_anchor_kind",
        "candidate_evidence_quote",
        "source_fingerprint",
    )
    @classmethod
    def _clean_evidence_repair_text(cls, value: str) -> str:
        return str(value or "").replace("\x00", "").strip()


class ResearchNoteEvidenceReviewBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decision: Literal["confirmed", "invalid"]
    source_index: int = Field(..., ge=0, le=239)
    source_path: str = Field(..., min_length=1, max_length=_CHAT_SOURCE_PATH_MAX_CHARS)
    capture_id: str = Field("", max_length=160)
    old_block_id: str = Field("", max_length=160)
    old_anchor_id: str = Field("", max_length=160)
    old_evidence_quote: str = Field("", max_length=12_000)
    expected_source_fingerprint: str = Field(..., min_length=1, max_length=96)
    current_block_id: str = Field("", max_length=160)
    current_anchor_id: str = Field("", max_length=160)
    current_anchor_kind: str = Field("", max_length=40)
    current_evidence_quote: str = Field(..., min_length=1, max_length=12_000)
    source_fingerprint: str = Field(..., min_length=1, max_length=96)

    @field_validator(
        "source_path",
        "capture_id",
        "old_block_id",
        "old_anchor_id",
        "old_evidence_quote",
        "expected_source_fingerprint",
        "current_block_id",
        "current_anchor_id",
        "current_anchor_kind",
        "current_evidence_quote",
        "source_fingerprint",
    )
    @classmethod
    def _clean_evidence_review_text(cls, value: str) -> str:
        return str(value or "").replace("\x00", "").strip()


class ResearchNoteEvidenceBaselineBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    expected_revision: int = Field(..., ge=1)


class ResearchNoteEvidenceMaintenanceItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    note_id: str = Field(..., min_length=1, max_length=120)
    expected_revision: int = Field(..., ge=1)

    @field_validator("note_id")
    @classmethod
    def _clean_note_id(cls, value: str) -> str:
        clean = str(value or "").replace("\x00", "").strip()
        if not clean:
            raise ValueError("note_id must not be blank")
        return clean


class ResearchNoteEvidenceMaintenanceBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    notes: list[ResearchNoteEvidenceMaintenanceItem] = Field(
        ...,
        min_length=1,
        max_length=_RESEARCH_NOTE_EVIDENCE_MAINTENANCE_LIMIT,
    )


class ResearchNoteCreateBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(..., min_length=1, max_length=_CHAT_TITLE_MAX_CHARS)
    content_markdown: str = Field(..., min_length=1, max_length=_CHAT_RESEARCH_NOTE_MAX_CHARS)
    project_id: str | None = Field(None, max_length=120)
    source_conv_id: str | None = Field(None, max_length=120)
    source_state: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=24)
    pinned: bool = False
    archived: bool = False

    @field_validator("title", "content_markdown")
    @classmethod
    def _strip_note_required_text(cls, value: str) -> str:
        clean = str(value or "").replace("\x00", "").strip()
        if not clean:
            raise ValueError("value must not be blank")
        return clean

    @field_validator("source_state")
    @classmethod
    def _bound_note_source_state(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(
            value,
            name="source_state",
            max_json_chars=_CHAT_RESEARCH_NOTE_SOURCE_STATE_MAX_JSON_CHARS,
        )

    @field_validator("tags")
    @classmethod
    def _clean_note_tags(cls, value: list[str]) -> list[str]:
        return [str(tag or "").replace("\x00", "").strip()[:48] for tag in value if str(tag or "").strip()]


class ResearchNoteUpdateBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    expected_revision: int | None = Field(None, ge=1)
    title: str | None = Field(None, max_length=_CHAT_TITLE_MAX_CHARS)
    content_markdown: str | None = Field(None, max_length=_CHAT_RESEARCH_NOTE_MAX_CHARS)
    source_state: dict[str, Any] | None = None
    project_id: str | None = Field(None, max_length=120)
    tags: list[str] | None = Field(None, max_length=24)
    pinned: bool | None = None
    archived: bool | None = None

    @field_validator("title", "content_markdown")
    @classmethod
    def _strip_note_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = str(value or "").replace("\x00", "").strip()
        if not clean:
            raise ValueError("value must not be blank")
        return clean

    @field_validator("source_state")
    @classmethod
    def _bound_optional_note_source_state(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        return _bounded_dict(
            value,
            name="source_state",
            max_json_chars=_CHAT_RESEARCH_NOTE_SOURCE_STATE_MAX_JSON_CHARS,
        )

    @field_validator("tags")
    @classmethod
    def _clean_optional_note_tags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return [str(tag or "").replace("\x00", "").strip()[:48] for tag in value if str(tag or "").strip()]


class UpdateConversationGuideBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: str | None = Field(None, max_length=40)
    bound_source_path: str | None = Field(None, max_length=_CHAT_SOURCE_PATH_MAX_CHARS)
    bound_source_name: str | None = Field(None, max_length=_CHAT_SOURCE_NAME_MAX_CHARS)
    bound_source_ready: bool | None = None


class RenameProjectBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(..., max_length=_CHAT_PROJECT_NAME_MAX_CHARS)


class UploadJobBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str = Field(..., max_length=120)


class ReaderSessionCreateBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    payload: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)
    title: str = Field("", max_length=_CHAT_READER_TITLE_MAX_CHARS)
    conversation_id: str = Field("", max_length=_CHAT_READER_CONVERSATION_ID_MAX_CHARS)
    message_id: int | None = None

    @field_validator("payload")
    @classmethod
    def _check_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(value, name="reader session payload", max_json_chars=_CHAT_READER_PAYLOAD_MAX_JSON_CHARS)

    @field_validator("state")
    @classmethod
    def _check_state(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(value, name="reader session state", max_json_chars=_CHAT_STATE_MAX_JSON_CHARS)


class ReaderSessionStatePatchBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: dict[str, Any] = Field(default_factory=dict)

    @field_validator("state")
    @classmethod
    def _check_state(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(value, name="reader session state", max_json_chars=_CHAT_STATE_MAX_JSON_CHARS)


class ConversationReaderStatePatchBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: dict[str, Any] = Field(default_factory=dict)

    @field_validator("state")
    @classmethod
    def _check_state(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(value, name="conversation reader state", max_json_chars=_CHAT_STATE_MAX_JSON_CHARS)


class ConversationResearchStatePatchBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: dict[str, Any] = Field(default_factory=dict)

    @field_validator("state")
    @classmethod
    def _check_state(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(value, name="conversation research state", max_json_chars=_CHAT_STATE_MAX_JSON_CHARS)


class CitationShelfBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    items: list[dict[str, Any]] = Field(default_factory=list, max_length=_CHAT_CITATION_SHELF_MAX_ITEMS)
    open: bool = False
    scope: str | None = Field(None, max_length=40)
    project_id: str | None = Field(None, max_length=120)
    allow_empty_overwrite: bool = False
    expected_revision: int | None = Field(None, ge=0)
    mutation_id: str = Field("", max_length=120)
    mutations: list[dict[str, Any]] = Field(default_factory=list, max_length=120)

    @field_validator("mutations")
    @classmethod
    def _check_mutations(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        _bounded_dict_list(value, name="shelf operations", max_items=120, max_json_chars=_CHAT_CITATION_SHELF_MAX_JSON_CHARS)
        for op in value:
            if not isinstance(op.get("id"), str) or not 1 <= len(op["id"]) <= 120:
                raise ValueError("Shelf operation requires a bounded ID")
            if not isinstance(op.get("clear", False), bool) or ("open" in op and not isinstance(op["open"], bool)):
                raise ValueError("Invalid shelf operation flags")
            for key in ("removedKeys", "removedIdentities", "order"):
                entries = op.get(key, [])
                if not isinstance(entries, list) or len(entries) > 120 or any(not isinstance(entry, str) for entry in entries):
                    raise ValueError("Invalid shelf operation keys")
            _bounded_dict_list(op.get("upserts", []), name="shelf upserts", max_items=120, max_json_chars=_CHAT_CITATION_SHELF_MAX_JSON_CHARS)
        if len({op["id"] for op in value}) != len(value):
            raise ValueError("Duplicate shelf operation ID")
        return value

    @field_validator("items")
    @classmethod
    def _check_items(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return _bounded_dict_list(
            value,
            name="citation shelf items",
            max_items=_CHAT_CITATION_SHELF_MAX_ITEMS,
            max_json_chars=_CHAT_CITATION_SHELF_MAX_JSON_CHARS,
        )


class CitationShelfAppendBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    item: dict[str, Any] = Field(default_factory=dict)
    open: bool = True
    scope: str | None = Field(None, max_length=40)
    project_id: str | None = Field(None, max_length=120)

    @field_validator("item")
    @classmethod
    def _check_item(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_dict(value, name="citation shelf item", max_json_chars=_CHAT_CITATION_SHELF_ITEM_MAX_JSON_CHARS)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
IMAGE_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
}
_CHAT_UPLOAD_JOB_LOCK = threading.Lock()
_CHAT_UPLOAD_JOBS: dict[str, dict] = {}
_CHAT_UPLOAD_JOB_TTL_S = 6 * 60 * 60
_CHAT_UPLOAD_JOB_MAX_ITEMS = 300
_CHAT_QUALITY_REFINE_LOCK = threading.Lock()
_CHAT_QUALITY_REFINE_RUNNING: set[str] = set()


def _chat_image_dir() -> Path:
    from api.deps import get_settings

    settings = get_settings()
    out = Path(settings.db_dir) / "_chat_uploads" / "images"
    ensure_dir(out)
    return out


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _reader_markdown_roots() -> list[Path]:
    try:
        settings = get_settings()
    except Exception:
        settings = None
    db_dir = getattr(settings, "db_dir", None) if settings is not None else None
    return unique_resolved_roots([
        _md_dir(),
        _project_root() / "tmp",
        db_dir,
        (Path(db_dir).expanduser() / "db") if db_dir else None,
        (Path(db_dir).expanduser().parent / "md_output") if db_dir else None,
    ])


def _public_reference_source_roots() -> list[Path]:
    settings = get_settings()
    return reference_source_roots(
        md_root=_md_dir(),
        db_dir=getattr(settings, "db_dir", None),
    )


def _resolve_public_reference_source_id(source_path: str) -> str:
    raw = str(source_path or "").strip()
    if not raw.replace("\\", "/").startswith(ROOT_RELATIVE_FILE_ID_PREFIX):
        return raw
    resolved = resolve_root_relative_file_id(raw, _public_reference_source_roots())
    if resolved is None:
        raise HTTPException(400, "source identifier is invalid or no longer available")
    return str(resolved)


def _is_public_reference_source_id(source_path: str) -> bool:
    return str(source_path or "").strip().replace("\\", "/").startswith(
        ROOT_RELATIVE_FILE_ID_PREFIX
    )


def _public_reader_state_record(record: Any, *, source_path: str) -> Any:
    if not isinstance(record, dict) or not _is_public_reference_source_id(source_path):
        return record
    return {**record, "source_path": source_path}


def _reader_session_store() -> ReaderSessionStore:
    settings = get_settings()
    return ReaderSessionStore(Path(settings.db_dir) / "_reader_sessions.json")


def _normalize_reader_session_payload(payload: dict[str, Any], *, require_allowed_source: bool = False) -> dict[str, Any]:
    rec = dict(payload or {})
    source_path = str(rec.get("sourcePath") or rec.get("source_path") or "").strip()
    if source_path:
        if require_allowed_source:
            source_path = _resolve_allowed_reader_source_path(source_path)
        rec["sourcePath"] = source_path
        rec.pop("source_path", None)
    source_name = str(rec.get("sourceName") or rec.get("source_name") or "").strip()
    if source_name:
        rec["sourceName"] = source_name
        rec.pop("source_name", None)
    return rec


def _resolve_reader_state_source_path(source_path: str) -> str:
    raw = str(source_path or "").strip()
    if not raw:
        raise HTTPException(400, "source_path required")
    return _resolve_allowed_reader_source_path(raw)


def _clean_reader_source_path_input(source_path: str) -> str:
    return clean_file_source_path_input(source_path)


def _safe_upload_stem(name: str) -> str:
    s0 = str(name or "").strip()
    out_chars: list[str] = []
    for ch in s0:
        try:
            if ch.isalnum():
                out_chars.append(ch)
            elif ch in ("-", "_", "."):
                out_chars.append(ch)
            elif ch.isspace():
                out_chars.append("-")
            else:
                out_chars.append("_")
        except Exception:
            out_chars.append("_")
    out = "".join(out_chars).strip(" ._-")
    return (out or "upload")[:72]


def _safe_upload_display_name(raw_name: str, *, fallback: str = "upload") -> str:
    clean = unquote(str(raw_name or ""), errors="replace")
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", clean).strip().replace("\\", "/")
    clean = clean.rsplit("/", 1)[-1].strip()
    clean = re.sub(r"\s+", " ", clean).strip()
    if clean in {"", ".", ".."}:
        clean = str(fallback or "upload").strip() or "upload"
    return clean[:160]


def _chat_image_url(path: str) -> str:
    return f"/api/chat/uploads/image?path={quote(_chat_image_public_path(path), safe='')}"


def _chat_image_public_path(path: str) -> str:
    raw = clean_file_source_path_input(path)
    if not raw:
        return ""
    return Path(raw.replace("\\", "/")).name


def _normalize_chat_image_attachment(item: dict) -> dict:
    rec = dict(item or {})
    path = str(rec.get("path") or "").strip()
    if path:
        rec["url"] = _chat_image_url(path)
    return rec


def _normalize_message_attachments(message: dict) -> dict:
    rec = dict(message or {})
    attachments = []
    for item in list(rec.get("attachments") or []):
        if not isinstance(item, dict):
            continue
        attachments.append(_normalize_chat_image_attachment(item))
    rec["attachments"] = attachments
    return rec


def _trace_int(value: object) -> int:
    try:
        return int(value or 0)
    except Exception:
        return 0


def _trace_float(value: object) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def _agent_trace_audit_summary(trace: dict, validation: dict | None = None) -> dict:
    existing = trace.get("summary") if isinstance(trace.get("summary"), dict) else {}
    verification = trace.get("verification") if isinstance(trace.get("verification"), dict) else {}
    context = trace.get("context") if isinstance(trace.get("context"), dict) else {}
    plan = trace.get("plan") if isinstance(trace.get("plan"), list) else []
    steps = trace.get("steps") if isinstance(trace.get("steps"), list) else []
    errors = trace.get("errors") if isinstance(trace.get("errors"), list) else []
    return {
        "available": True,
        "mode": str(trace.get("mode") or ""),
        "question_type": str(existing.get("question_type") or trace.get("question_type") or "unknown"),
        "status": str(existing.get("status") or trace.get("status") or ""),
        "query_scope": str(existing.get("query_scope") or context.get("query_scope") or ""),
        "requested_query_scope": str(existing.get("requested_query_scope") or context.get("requested_query_scope") or ""),
        "total_claims": _trace_int(existing.get("total_claims") if "total_claims" in existing else verification.get("total_claims")),
        "supported_claims": _trace_int(existing.get("supported_claims") if "supported_claims" in existing else verification.get("supported_claims")),
        "unsupported_claims": _trace_int(existing.get("unsupported_claims") if "unsupported_claims" in existing else verification.get("unsupported_claims")),
        "support_ratio": _trace_float(existing.get("support_ratio")),
        "plan_step_count": _trace_int(existing.get("plan_step_count") if "plan_step_count" in existing else len(plan)),
        "tool_call_count": _trace_int(existing.get("tool_call_count") if "tool_call_count" in existing else len(steps)),
        "has_errors": bool(existing.get("has_errors")) if "has_errors" in existing else bool(errors),
        "schema_ok": bool((validation or {}).get("ok", False)),
    }


def _recover_stale_live_assistant_messages(messages: list[dict], store) -> list[dict]:
    if not messages:
        return messages
    try:
        locale = load_prefs().get("ui_locale")
    except Exception:
        locale = ""
    replacement = generation_interrupted_message(locale)
    for msg in messages:
        if str(msg.get("role") or "") != "assistant":
            continue
        content = str(msg.get("content") or "")
        if not _is_live_assistant_text(content):
            continue
        task_id = _live_assistant_task_id(content)
        if task_id and _gen_has_active_task_id(task_id):
            continue
        try:
            mid = int(msg.get("id") or 0)
        except Exception:
            mid = 0
        if mid <= 0:
            continue
        meta = dict(msg.get("meta") or {})
        meta.update({
            "generation_status": "interrupted",
            "generation_task_id": task_id,
        })
        try:
            store.update_message_content(mid, replacement)
            store.merge_message_meta(mid, meta)
        except Exception:
            pass
        msg["content"] = replacement
        msg["meta"] = meta
    return messages


def _resolve_allowed_paper_guide_source_path(source_path: str) -> str:
    raw = _clean_reader_source_path_input(source_path)
    if not raw:
        return ""
    raw = _resolve_public_reference_source_id(raw)
    try:
        pdf_root = _pdf_dir()
        md_root = _md_dir()
    except Exception as exc:
        raise HTTPException(500, "library directories unavailable") from exc

    suffix = Path(raw).suffix.lower()
    if suffix.endswith(".md"):
        md_path = _resolve_paper_guide_md_path(raw, md_root=md_root, db_dir=getattr(get_settings(), "db_dir", None), pdf_root=pdf_root)
        if md_path is None:
            raise HTTPException(400, "source markdown must be within the configured markdown directory")
        return str(md_path)

    if suffix == ".pdf":
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = Path(pdf_root) / candidate
        resolved = resolved_path(candidate)
        if resolved is None or resolved.suffix.lower() != ".pdf":
            raise HTTPException(400, "source path must point to a PDF")
        if not path_is_within_roots(resolved, [pdf_root]):
            raise HTTPException(400, "source PDF must be within the configured PDF directory")
        if not resolved.is_file():
            raise HTTPException(404, "source PDF not found")
        return str(resolved)

    raise HTTPException(400, "source path must point to a PDF or converted markdown")


def _resolve_allowed_reader_source_path(source_path: str) -> str:
    raw = _clean_reader_source_path_input(source_path)
    if not raw:
        raise HTTPException(400, "reader sourcePath required")
    raw = _resolve_public_reference_source_id(raw)
    suffix = Path(raw).suffix.lower()
    if suffix.endswith(".md"):
        try:
            pdf_root = _pdf_dir()
            md_root = _md_dir()
        except Exception as exc:
            raise HTTPException(500, "library directories unavailable") from exc
        try:
            settings = get_settings()
        except Exception:
            settings = None
        md_path = _resolve_paper_guide_md_path(raw, md_root=md_root, db_dir=getattr(settings, "db_dir", None), pdf_root=pdf_root)
        if md_path is None:
            md_path = resolve_existing_file_under_roots(raw, _reader_markdown_roots())
        if md_path is None:
            raise HTTPException(400, "source markdown must be within an allowed reader directory")
        return str(md_path)
    if suffix == ".pdf":
        return _resolve_allowed_paper_guide_source_path(raw)
    raise HTTPException(400, "source path must point to a PDF or converted markdown")


def _resolve_chat_upload_pdf_path(path_raw: str) -> Path:
    raw = str(path_raw or "").strip()
    if not raw:
        raise FileNotFoundError("pdf file not found")
    try:
        pdf_root = _pdf_dir()
    except Exception as exc:
        raise RuntimeError("library PDF directory is unavailable") from exc
    resolved = resolve_verified_pdf_file_under_roots(raw, [pdf_root])
    if resolved is not None:
        return resolved
    candidate = resolved_path(raw)
    if candidate is None:
        raise FileNotFoundError("pdf file not found")
    if not path_is_within_roots(candidate, [pdf_root]):
        raise ValueError("pdf file must be within the configured PDF directory")
    if candidate.suffix.lower() != ".pdf":
        raise ValueError("pdf file must be a PDF")
    try:
        exists = candidate.is_file()
    except Exception:
        exists = False
    if exists:
        raise ValueError("pdf file is not a valid PDF")
    raise FileNotFoundError("pdf file not found")


def _bind_pdf_source_to_conversation(*, conv_id: str, source_path: str, source_name: str = "") -> None:
    cid = str(conv_id or "").strip()
    src = str(source_path or "").strip()
    if (not cid) or (not src):
        return
    try:
        store = get_chat_store()
        if not store.get_conversation(cid):
            return
        store.bind_conversation_source(cid, src, source_name)
    except Exception:
        return


def _kickoff_paper_guide_prefetch_if_needed(
    *,
    mode: str,
    source_path: str,
    source_name: str,
    source_ready: bool,
) -> None:
    mode_norm = str(mode or "").strip().lower()
    src = str(source_path or "").strip()
    if mode_norm != "paper_guide":
        return
    if (not src) or (not bool(source_ready)):
        return
    try:
        settings = get_settings()
    except Exception:
        settings = None
    try:
        md_root = _md_dir()
    except Exception:
        md_root = None
    try:
        pdf_root = _pdf_dir()
    except Exception:
        pdf_root = None
    try:
        kickoff_paper_guide_prefetch(
            source_path=src,
            source_name=str(source_name or "").strip(),
            db_dir=(getattr(settings, "db_dir", None) if settings is not None else None),
            md_root=md_root,
            pdf_root=pdf_root,
            library_db_path=(getattr(settings, "library_db_path", None) if settings is not None else None),
        )
    except Exception:
        return


def _coerce_bool_flag(value: object) -> bool:
    try:
        return bool(int(value or 0))
    except Exception:
        return bool(value)


def _chat_pdf_ingest_status_payload(job_id: str, record: dict) -> dict:
    rec = dict(record or {})
    ingest_status = str(rec.get("ingest_status") or "")
    return {
        "ingest_job_id": job_id,
        "kind": "pdf",
        "name": str(rec.get("name") or ""),
        "sha1": str(rec.get("sha1") or ""),
        "path": str(rec.get("path") or ""),
        "status": "saved" if ingest_status in {"processing", "renaming", "converting", "ingesting", "ready"} else ("duplicate" if ingest_status == "duplicate" else "error"),
        "ready": bool(rec.get("ready")),
        "ingest_status": ingest_status,
        "md_path": str(rec.get("md_path") or ""),
        "error": str(rec.get("error") or ""),
        "quality_status": str(rec.get("quality_status") or ""),
        "quality_stage": str(rec.get("quality_stage") or ""),
        "quality_error": str(rec.get("quality_error") or ""),
    }


def _speed_mode_needs_quality_refine(speed_mode: str) -> bool:
    mode = str(speed_mode or "").strip().lower()
    return mode in {"ultra_fast", "no_llm", "fast"}


def _start_chat_pdf_quality_refine(job_id: str) -> None:
    rec = _get_chat_pdf_ingest_job(job_id) or {}
    if not isinstance(rec, dict):
        return
    if (not bool(rec.get("ready"))) or str(rec.get("ingest_status") or "") != "ready":
        return
    if str(rec.get("quality_status") or "") not in {"pending", "error"}:
        return
    pdf_path = Path(str(rec.get("path") or "")).expanduser()
    if (not str(pdf_path)) or (not _path_exists(pdf_path)):
        _set_chat_pdf_ingest_job(job_id, {"quality_status": "error", "quality_error": "pdf file not found"})
        return
    try:
        dedupe_key = str(pdf_path.resolve())
    except Exception:
        dedupe_key = str(pdf_path)
    with _CHAT_QUALITY_REFINE_LOCK:
        if dedupe_key in _CHAT_QUALITY_REFINE_RUNNING:
            return
        _CHAT_QUALITY_REFINE_RUNNING.add(dedupe_key)
    _set_chat_pdf_ingest_job(
        job_id,
        {
            "cancel_requested": False,
            "quality_status": "running",
            "quality_stage": "refining",
            "quality_error": "",
        },
    )

    def _run() -> None:
        try:
            result = refine_pdf_with_full_llm_replace(
                pdf_path=pdf_path,
                progress_cb=lambda stage: _set_chat_pdf_ingest_job(job_id, {"quality_status": "running", "quality_stage": str(stage or "refining")}),
                cancel_cb=lambda: _chat_pdf_ingest_cancel_requested(job_id),
            )
            if bool(result.get("ready")):
                rec_done = _get_chat_pdf_ingest_job(job_id) or {}
                md_path = str(result.get("md_path") or rec_done.get("md_path") or "")
                _set_chat_pdf_ingest_job(
                    job_id,
                    {
                        "quality_status": "ready",
                        "quality_stage": "ready",
                        "quality_error": "",
                        "md_path": md_path,
                    },
                )
                _bind_pdf_source_to_conversation(
                    conv_id=str(rec_done.get("conv_id") or ""),
                    source_path=md_path or str(rec_done.get("path") or ""),
                    source_name=str(rec_done.get("name") or ""),
                )
            elif bool(result.get("cancelled")):
                _set_chat_pdf_ingest_job(job_id, {"quality_status": "cancelled", "quality_stage": "cancelled", "quality_error": "cancelled"})
            else:
                _set_chat_pdf_ingest_job(
                    job_id,
                    {
                        "quality_status": "error",
                        "quality_stage": "error",
                        "quality_error": str(result.get("error") or "quality refine failed"),
                    },
                )
        except Exception as exc:
            _set_chat_pdf_ingest_job(
                job_id,
                {
                    "quality_status": "error",
                    "quality_stage": "error",
                    "quality_error": str(exc),
                },
            )
        finally:
            with _CHAT_QUALITY_REFINE_LOCK:
                _CHAT_QUALITY_REFINE_RUNNING.discard(dedupe_key)

    threading.Thread(target=_run, daemon=True, name=f"chat_pdf_refine_{job_id[:8]}").start()


def _set_chat_pdf_ingest_job(job_id: str, payload: dict) -> None:
    with _CHAT_UPLOAD_JOB_LOCK:
        _prune_chat_upload_jobs_locked()
        current = dict(_CHAT_UPLOAD_JOBS.get(job_id) or {})
        current.update(payload or {})
        current["updated_at"] = time.time()
        _CHAT_UPLOAD_JOBS[job_id] = current


def _chat_upload_job_running(record: dict) -> bool:
    ingest_status = str(record.get("ingest_status") or "")
    quality_status = str(record.get("quality_status") or "")
    return ingest_status in {"processing", "renaming", "converting", "ingesting"} or quality_status in {"pending", "running"}


def _prune_chat_upload_jobs_locked(*, now: float | None = None) -> int:
    current_time = time.time() if now is None else float(now)
    cutoff = current_time - _CHAT_UPLOAD_JOB_TTL_S
    removed = 0
    for job_id, rec in list(_CHAT_UPLOAD_JOBS.items()):
        if not isinstance(rec, dict) or _chat_upload_job_running(rec):
            continue
        try:
            ts = float(rec.get("updated_at") or rec.get("created_at") or current_time)
        except Exception:
            ts = current_time
        if ts < cutoff:
            _CHAT_UPLOAD_JOBS.pop(job_id, None)
            removed += 1
    if len(_CHAT_UPLOAD_JOBS) > _CHAT_UPLOAD_JOB_MAX_ITEMS:
        candidates: list[tuple[float, str]] = []
        for job_id, rec in _CHAT_UPLOAD_JOBS.items():
            if not isinstance(rec, dict) or _chat_upload_job_running(rec):
                continue
            try:
                ts = float(rec.get("updated_at") or rec.get("created_at") or current_time)
            except Exception:
                ts = current_time
            candidates.append((ts, job_id))
        overflow = len(_CHAT_UPLOAD_JOBS) - _CHAT_UPLOAD_JOB_MAX_ITEMS
        for _ts, job_id in sorted(candidates)[: max(0, overflow)]:
            _CHAT_UPLOAD_JOBS.pop(job_id, None)
            removed += 1
    return removed


def _get_chat_pdf_ingest_job(job_id: str) -> dict | None:
    with _CHAT_UPLOAD_JOB_LOCK:
        _prune_chat_upload_jobs_locked()
        rec = _CHAT_UPLOAD_JOBS.get(job_id)
        if not isinstance(rec, dict):
            return None
        return dict(rec)


def _chat_pdf_ingest_cancel_requested(job_id: str) -> bool:
    with _CHAT_UPLOAD_JOB_LOCK:
        rec = _CHAT_UPLOAD_JOBS.get(job_id)
        return bool(isinstance(rec, dict) and rec.get("cancel_requested"))


def _terminate_job_proc(proc: object | None) -> None:
    if proc is None:
        return
    try:
        poll = getattr(proc, "poll", None)
        if callable(poll) and poll() is not None:
            return
    except Exception:
        return
    try:
        terminate = getattr(proc, "terminate", None)
        wait = getattr(proc, "wait", None)
        if callable(terminate):
            terminate()
        if callable(wait):
            wait(timeout=4)
    except Exception:
        pass
    try:
        poll = getattr(proc, "poll", None)
        kill = getattr(proc, "kill", None)
        wait = getattr(proc, "wait", None)
        if callable(poll) and poll() is None and callable(kill):
            kill()
        if callable(wait):
            wait(timeout=2)
    except Exception:
        pass


def _start_chat_pdf_ingest_job(
    *,
    pdf_path: Path,
    speed_mode: str,
    display_name: str,
    sha1: str = "",
    conv_id: str = "",
) -> str:
    job_id = uuid.uuid4().hex
    quality_pending = _speed_mode_needs_quality_refine(speed_mode)
    _set_chat_pdf_ingest_job(
        job_id,
        {
            "job_id": job_id,
            "name": display_name,
            "sha1": sha1,
            "path": str(pdf_path),
            "conv_id": str(conv_id or "").strip(),
            "ready": False,
            "ingest_status": "renaming",
            "speed_mode": str(speed_mode or "balanced"),
            "cancel_requested": False,
            "error": "",
            "md_path": "",
            "quality_status": "pending" if quality_pending else "none",
            "quality_stage": "pending" if quality_pending else "",
            "quality_error": "",
            "created_at": time.time(),
        },
    )

    def _run() -> None:
        def _progress(stage: str) -> None:
            if _chat_pdf_ingest_cancel_requested(job_id):
                return
            _set_chat_pdf_ingest_job(job_id, {"ingest_status": str(stage or "processing")})

        def _set_ingest_proc(proc: object | None) -> None:
            _set_chat_pdf_ingest_job(job_id, {"ingest_proc": proc})

        current_pdf_path = pdf_path
        current_display_name = str(display_name or pdf_path.name)
        if not _chat_pdf_ingest_cancel_requested(job_id):
            try:
                renamed = auto_rename_saved_pdf_in_library(pdf_path=pdf_path, base_name=current_display_name)
                renamed_path = Path(str(renamed.get("path") or "")).expanduser()
                if _path_exists(renamed_path):
                    current_pdf_path = renamed_path
                current_display_name = str(renamed.get("name") or current_display_name)
                _set_chat_pdf_ingest_job(
                    job_id,
                    {
                        "path": str(current_pdf_path),
                        "name": current_display_name,
                        "sha1": str(renamed.get("sha1") or sha1 or ""),
                    },
                )
            except Exception:
                current_pdf_path = pdf_path
                current_display_name = str(display_name or pdf_path.name)

        try:
            result = quick_ingest_pdf(
                pdf_path=current_pdf_path,
                speed_mode=speed_mode,
                progress_cb=_progress,
                cancel_cb=lambda: _chat_pdf_ingest_cancel_requested(job_id),
                ingest_proc_cb=_set_ingest_proc,
            )
        except Exception as exc:
            result = {"ready": False, "error": str(exc)}
        if _chat_pdf_ingest_cancel_requested(job_id) or bool(result.get("cancelled")):
            payload = {
                "ready": False,
                "ingest_status": "cancelled",
                "error": "cancelled",
                "ingest_proc": None,
            }
            if quality_pending:
                payload.update({
                    "quality_status": "cancelled",
                    "quality_stage": "cancelled",
                    "quality_error": "cancelled",
                })
            _set_chat_pdf_ingest_job(job_id, payload)
            return
        ready = bool(result.get("ready"))
        result_error = str(result.get("error") or "")
        quality_update: dict[str, str] = {}
        if quality_pending and not ready:
            quality_update = {
                "quality_status": "error",
                "quality_stage": "error",
                "quality_error": result_error or "ingest failed before quality refine",
            }
        elif quality_pending and ready and not bool(result.get("out_folder")):
            quality_update = {
                "quality_status": "error",
                "quality_stage": "error",
                "quality_error": "quality refine was not started after ingest",
            }
        payload = {
            "ready": ready,
            "ingest_status": "ready" if ready else "error",
            "error": result_error,
            "md_path": str(result.get("md_path") or ""),
            "ingest_proc": None,
        }
        payload.update(quality_update)
        _set_chat_pdf_ingest_job(
            job_id,
            payload,
        )
        if ready:
            rec_done = _get_chat_pdf_ingest_job(job_id) or {}
            _bind_pdf_source_to_conversation(
                conv_id=str(rec_done.get("conv_id") or ""),
                source_path=str(rec_done.get("md_path") or rec_done.get("path") or ""),
                source_name=str(rec_done.get("name") or ""),
            )
            if _speed_mode_needs_quality_refine(speed_mode) and bool(result.get("out_folder")):
                _start_chat_pdf_quality_refine(job_id)

    threading.Thread(target=_run, daemon=True, name=f"chat_pdf_ingest_{job_id[:8]}").start()
    return job_id


def _cancel_chat_pdf_ingest_job(job_id: str) -> dict | None:
    proc: object | None = None
    with _CHAT_UPLOAD_JOB_LOCK:
        rec = _CHAT_UPLOAD_JOBS.get(job_id)
        if not isinstance(rec, dict):
            return None
        current = dict(rec)
        ingest_status = str(current.get("ingest_status") or "")
        quality_status = str(current.get("quality_status") or "")
        ingest_running = ingest_status in {"processing", "renaming", "converting", "ingesting"}
        quality_running = quality_status in {"pending", "running"}
        if (not ingest_running) and (not quality_running):
            return current

        current["cancel_requested"] = True
        if ingest_running:
            current["ingest_status"] = "cancelled"
            current["ready"] = False
            current["error"] = "cancelled"
            proc = current.get("ingest_proc")
        if quality_running:
            current["quality_status"] = "cancelled"
            current["quality_stage"] = "cancelled"
            current["quality_error"] = "cancelled"
        _CHAT_UPLOAD_JOBS[job_id] = current
    _terminate_job_proc(proc)
    return _get_chat_pdf_ingest_job(job_id)


def _retry_chat_pdf_ingest_job(job_id: str) -> dict | None:
    rec = _get_chat_pdf_ingest_job(job_id)
    if not isinstance(rec, dict):
        return None
    status = str(rec.get("ingest_status") or "")
    if status in {"processing", "renaming", "converting", "ingesting"}:
        raise RuntimeError("job still running")
    pdf_path = _resolve_chat_upload_pdf_path(str(rec.get("path") or ""))
    new_job_id = _start_chat_pdf_ingest_job(
        pdf_path=pdf_path,
        speed_mode=str(rec.get("speed_mode") or "balanced"),
        display_name=str(rec.get("name") or pdf_path.name),
        sha1=str(rec.get("sha1") or ""),
        conv_id=str(rec.get("conv_id") or ""),
    )
    return _get_chat_pdf_ingest_job(new_job_id)


def _retry_chat_pdf_quality_refine_job(job_id: str) -> dict | None:
    rec = _get_chat_pdf_ingest_job(job_id)
    if not isinstance(rec, dict):
        return None
    if (not bool(rec.get("ready"))) or str(rec.get("ingest_status") or "") != "ready":
        raise RuntimeError("ingest not ready")
    quality_status = str(rec.get("quality_status") or "")
    if quality_status in {"pending", "running"}:
        raise RuntimeError("quality refine still running")
    if quality_status in {"none", ""}:
        raise RuntimeError("quality refine not enabled for this job")
    _resolve_chat_upload_pdf_path(str(rec.get("path") or ""))
    _set_chat_pdf_ingest_job(
        job_id,
        {
            "cancel_requested": False,
            "quality_status": "pending",
            "quality_stage": "pending",
            "quality_error": "",
        },
    )
    _start_chat_pdf_quality_refine(job_id)
    return _get_chat_pdf_ingest_job(job_id)


def _sniff_image_ext(data: bytes) -> str:
    return sniff_image_ext(data)


def _claimed_image_ext(raw_name: str, raw_mime: str) -> str:
    suffix = Path(_safe_upload_display_name(raw_name)).suffix.lower()
    if suffix in IMAGE_EXTS:
        return suffix
    return IMAGE_MIME_TO_EXT.get(str(raw_mime or "").strip().lower(), "")


def _save_chat_image(*, raw_name: str, data: bytes, sha1: str) -> dict:
    img_dir = _chat_image_dir()
    mime = verified_image_bytes_mime(data)
    if not mime:
        raise ValueError("invalid image file")
    ext = _sniff_image_ext(data) or image_ext_for_mime(mime)
    if not ext:
        raise ValueError("invalid image file")
    display_name = _safe_upload_display_name(raw_name, fallback=f"pasted-{int(time.time())}{ext}")
    stem_seed = Path(display_name).stem or f"pasted-{int(time.time())}"
    safe_stem = _safe_upload_stem(stem_seed)
    dest_img = img_dir / f"{safe_stem}-{sha1[:10]}{ext}"
    duplicate = False
    if dest_img.exists():
        existing_mime = resolve_verified_image_file_under_roots(dest_img, [img_dir])
        duplicate = bool(existing_mime and existing_mime[1] == mime)
    if not duplicate:
        tmp = dest_img.with_name(f".{dest_img.name}.{uuid.uuid4().hex[:10]}.tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(dest_img)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
    return {
        "kind": "image",
        "status": "duplicate" if duplicate else "saved",
        "name": display_name or dest_img.name,
        "sha1": sha1,
        "mime": mime,
        "path": dest_img.name,
        "attachment": {
            "sha1": sha1,
            "path": dest_img.name,
            "name": display_name or dest_img.name,
            "mime": mime,
            "url": _chat_image_url(dest_img.name),
        },
    }


@router.post(
    "/chat/research-agent",
    response_model=ResearchAgentResponse,
    dependencies=[Depends(require_generation_rate_limit)],
)
def run_chat_research_agent(body: ResearchAgentRequest) -> ResearchAgentResponse:
    query = str(body.query or body.prompt or "").strip()
    if not query:
        raise HTTPException(400, "query required")
    settings = get_settings()
    source_lock_path = str(body.source_lock_path or "").strip()
    if source_lock_path:
        source_lock_path = _resolve_allowed_paper_guide_source_path(source_lock_path)
    source_lock_name = str(body.source_lock_name or "").strip()
    payload = run_research_agent(
        query,
        db_dir=settings.db_dir,
        settings=settings,
        top_k=body.top_k,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        query_scope=body.query_scope,
        selected_research_context=body.prompt_context or {},
        current_source_path=source_lock_path,
        current_source_name=source_lock_name,
        external_supplement_mode=body.external_supplement_mode,
    )
    return ResearchAgentResponse.model_validate(payload)


def _load_library_citation_records_safely(limit: int = 5000) -> list[dict[str, Any]]:
    try:
        settings = get_settings()
        lib_db = getattr(settings, "library_db_path", None)
        if lib_db:
            return LibraryStore(lib_db).list_citation_records(limit=limit)
    except Exception:
        pass
    return []


@router.post("/chat/research-note/export")
def export_chat_research_note(body: ResearchNoteExportBody):
    markdown_body = body.content_markdown
    if body.include_sources_appendix and body.source_state:
        markdown_body, _ = compose_research_note_markdown_with_sources(
            body.content_markdown,
            body.source_state,
            library_records=_load_library_citation_records_safely(),
            include_sources_appendix=True,
            locale=body.locale,
        )
    try:
        content = research_note_docx(body.title, markdown_body)
    except Exception as exc:
        raise HTTPException(500, "research note export failed") from exc
    filename = research_note_filename(body.title)
    ascii_filename = research_note_filename(body.title.encode("ascii", "ignore").decode())
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_filename}"; '
                f"filename*=UTF-8''{quote(filename)}"
            ),
        },
    )


@router.post("/chat/research-note/export-markdown")
def export_chat_research_note_markdown(body: ResearchNoteExportBody):
    markdown_body, citekey_count = compose_research_note_markdown_with_sources(
        body.content_markdown,
        body.source_state,
        library_records=_load_library_citation_records_safely() if body.include_sources_appendix else None,
        include_sources_appendix=bool(body.include_sources_appendix),
        locale=body.locale,
    )
    return {
        "markdown": markdown_body,
        "citekey_count": citekey_count,
    }


@router.post("/chat/research-note/export-bibtex")
def export_chat_research_note_bibtex(body: ResearchNoteBibtexExportBody):
    library_records = _load_library_citation_records_safely()
    try:
        bib_text, entry_count = build_research_note_bibtex(
            body.title,
            body.source_state,
            library_records=library_records,
        )
    except Exception as exc:
        raise HTTPException(500, "research note BibTeX export failed") from exc
    filename = research_note_bibtex_filename(body.title)
    ascii_filename = research_note_bibtex_filename(body.title.encode("ascii", "ignore").decode())
    return Response(
        content=bib_text.encode("utf-8"),
        media_type="application/x-bibtex; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_filename}"; '
                f"filename*=UTF-8''{quote(filename)}"
            ),
            "X-KB-Bibtex-Count": str(entry_count),
        },
    )


@router.post("/chat/research-note/evidence-context")
def get_chat_research_note_evidence_context(body: ResearchNoteEvidenceContextBody):
    source_path = _resolve_allowed_reader_source_path(body.source_path)
    try:
        settings = get_settings()
        md_path = _resolve_paper_guide_md_path(
            source_path,
            md_root=_md_dir(),
            db_dir=getattr(settings, "db_dir", None),
            pdf_root=_pdf_dir(),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, "library directories unavailable") from exc
    if md_path is None:
        return {
            "status": "unavailable",
            "reason": "converted_markdown_missing",
            "source_name": body.source_name or Path(body.source_path).name,
            "heading_path": body.heading_path,
            "page_start": body.page_start,
            "page_end": body.page_end,
            "before": [],
            "target": None,
            "after": [],
            "candidates": [],
            "can_open_exact": False,
            "reader_open": None,
            "source_fingerprint": "",
            "source_changed": bool(body.source_fingerprint),
            "context_snapshot": None,
        }
    try:
        return build_research_note_evidence_context(
            md_path=md_path,
            source_path=body.source_path,
            source_name=body.source_name,
            heading_path=body.heading_path,
            evidence_quote=body.evidence_quote,
            block_id=body.block_id,
            anchor_id=body.anchor_id,
            anchor_kind=body.anchor_kind,
            page_start=body.page_start,
            page_end=body.page_end,
            source_fingerprint=body.source_fingerprint,
            saved_context_snapshot=body.evidence_context_snapshot,
        )
    except Exception as exc:
        raise HTTPException(500, "research note evidence context failed") from exc


def _resolve_research_note_evidence_md_path(
    source_path: str,
    *,
    md_root: Path,
    pdf_root: Path,
    db_dir: Path | str | None,
) -> tuple[Path | None, str]:
    """Resolve readable evidence and classify failures owned by the system.

    Resolve the converted Markdown first so a retained conversion remains
    usable after its PDF is removed. Only then require the saved reader path.
    The caller persists the returned reason and applies bounded retry policy.
    """
    raw = str(source_path or "").strip()
    if not raw:
        return None, "source_lost"
    try:
        direct_md = _resolve_paper_guide_md_path(
            raw,
            md_root=md_root,
            db_dir=db_dir,
            pdf_root=pdf_root,
        )
    except Exception:
        return None, "verification_failed"
    if direct_md is not None:
        return direct_md, ""

    try:
        allowed_source = _resolve_allowed_reader_source_path(raw)
    except HTTPException as exc:
        if exc.status_code in {400, 404}:
            return None, "source_missing"
        return None, "verification_failed"
    except Exception:
        return None, "verification_failed"

    allowed_path = Path(allowed_source)
    if allowed_path.suffix.lower().endswith(".md") and allowed_path.is_file():
        return allowed_path, ""

    try:
        md_path = _resolve_paper_guide_md_path(
            allowed_source,
            md_root=md_root,
            db_dir=db_dir,
            pdf_root=pdf_root,
        )
    except Exception:
        return None, "verification_failed"
    if md_path is not None:
        return md_path, ""
    if Path(allowed_source).suffix.lower() == ".pdf":
        return None, "conversion_pending"
    return None, "source_missing"


def _capture_chat_research_note_evidence_context_baseline(
    note_id: str,
    expected_revision: int,
    *,
    source_path_filter: tuple[str, ...] | None = None,
    refresh_existing: bool = False,
):
    store = get_chat_store()
    note = store.get_research_note(note_id)
    if note is None:
        raise HTTPException(404, "research note not found")
    if int(note.get("revision") or 1) != expected_revision:
        raise HTTPException(409, "research note changed; reload before establishing evidence baselines")

    source_state = note.get("source_state") if isinstance(note.get("source_state"), dict) else {}
    links = source_state.get("links")
    links = links if isinstance(links, list) else []
    next_source_state = source_state
    summary: dict[str, Any] = {
        "total": 0,
        "created": 0,
        "skipped": 0,
        "failed": 0,
        "reasons": {},
    }
    items: list[dict[str, Any]] = []
    checked_at = time.time()

    try:
        settings = get_settings()
        md_root = _md_dir()
        pdf_root = _pdf_dir()
    except Exception as exc:
        raise HTTPException(500, "library directories unavailable") from exc

    def record_result(
        source_index: int,
        link: dict[str, Any],
        *,
        status: Literal["created", "skipped", "failed"],
        reason: str,
        source_fingerprint: str = "",
    ) -> None:
        nonlocal next_source_state
        if status == "created":
            next_source_state = resolve_research_note_source_baseline_check(
                next_source_state,
                source_index=source_index,
                reason=reason,
                source_fingerprint=source_fingerprint,
                resolved_at=checked_at,
            )
        elif reason not in {"already_present", "invalid"}:
            persisted_links = next_source_state.get("links")
            persisted_link = (
                persisted_links[source_index]
                if isinstance(persisted_links, list) and 0 <= source_index < len(persisted_links)
                else None
            )
            previous_check = (
                persisted_link.get("evidence_baseline_check")
                if isinstance(persisted_link, dict)
                else None
            )
            retry_count: int | None = None
            retry_after: float | None = None
            terminal = reason in RESEARCH_NOTE_EVIDENCE_SYSTEM_TERMINAL_REASONS
            is_system_retry = bool(
                status == "failed" or reason in RESEARCH_NOTE_EVIDENCE_SYSTEM_RETRY_REASONS
            )
            if is_system_retry:
                previous_reason = str(previous_check.get("reason") or "") if isinstance(previous_check, dict) else ""
                try:
                    previous_count = int(previous_check.get("retry_count") or 0) if isinstance(previous_check, dict) else 0
                except (TypeError, ValueError):
                    previous_count = 0
                same_issue = bool(
                    _research_note_evidence_system_issue_family(previous_reason)
                    and _research_note_evidence_system_issue_family(previous_reason)
                    == _research_note_evidence_system_issue_family(reason)
                )
                retry_count = max(1, previous_count + 1) if same_issue else 1
                if retry_count >= _RESEARCH_NOTE_EVIDENCE_RETRY_ATTEMPT_LIMIT:
                    reason = _research_note_evidence_terminal_reason(reason)
                    status = "skipped"
                    terminal = True
                    retry_count = _RESEARCH_NOTE_EVIDENCE_RETRY_ATTEMPT_LIMIT
                else:
                    delay_index = retry_count - 1
                    retry_after = checked_at + _RESEARCH_NOTE_EVIDENCE_RETRY_DELAYS_S[delay_index]
            elif terminal:
                try:
                    retry_count = int(previous_check.get("retry_count") or 0) if isinstance(previous_check, dict) else 0
                except (TypeError, ValueError):
                    retry_count = 0
                retry_count = max(_RESEARCH_NOTE_EVIDENCE_RETRY_ATTEMPT_LIMIT, retry_count)
            persisted_checked_at = checked_at
            if (
                terminal
                and isinstance(previous_check, dict)
                and str(previous_check.get("reason") or "") == reason
                and bool(previous_check.get("terminal"))
            ):
                try:
                    previous_checked_at = float(previous_check.get("checked_at") or 0)
                except (TypeError, ValueError):
                    previous_checked_at = 0.0
                if previous_checked_at > 0:
                    persisted_checked_at = previous_checked_at
            next_source_state = record_research_note_source_baseline_check(
                next_source_state,
                source_index=source_index,
                status=status,
                reason=reason,
                source_fingerprint=source_fingerprint,
                checked_at=persisted_checked_at,
                maintenance_version=RESEARCH_NOTE_EVIDENCE_MAINTENANCE_VERSION,
                retry_count=retry_count,
                retry_after=retry_after,
                terminal=terminal,
            )
        elif reason in {"already_present", "invalid"}:
            next_source_state = resolve_research_note_source_baseline_check(
                next_source_state,
                source_index=source_index,
                reason=reason,
                source_fingerprint=source_fingerprint,
                resolved_at=checked_at,
            )
        summary[status] = int(summary[status]) + 1
        reason_counts = summary["reasons"]
        reason_counts[reason] = int(reason_counts.get(reason) or 0) + 1
        item = {
            "source_index": source_index,
            "source_name": str(link.get("source_name") or link.get("label") or "").strip(),
            "status": status,
            "reason": reason,
        }
        persisted_links = next_source_state.get("links")
        persisted_link = persisted_links[source_index] if isinstance(persisted_links, list) else None
        persisted_check = persisted_link.get("evidence_baseline_check") if isinstance(persisted_link, dict) else None
        if isinstance(persisted_check, dict) and persisted_check.get("reason") == reason:
            item["checked_at"] = persisted_check.get("checked_at")
            item["resolution_mode"] = persisted_check.get("resolution_mode") or (
                research_note_evidence_resolution_mode(
                    reason,
                    terminal=bool(persisted_check.get("terminal")),
                )
            )
        else:
            item["resolution_mode"] = research_note_evidence_resolution_mode(
                reason,
                terminal=reason in RESEARCH_NOTE_EVIDENCE_SYSTEM_TERMINAL_REASONS,
            )
        items.append(item)

    for source_index, raw_link in enumerate(links):
        if not isinstance(raw_link, dict) or str(raw_link.get("kind") or "").strip() == "answer":
            continue
        source_path_raw = str(raw_link.get("source_path") or "").strip()
        if source_path_filter is not None and not research_note_source_path_matches(
            source_path_raw,
            source_path_filter,
        ):
            continue
        summary["total"] = int(summary["total"]) + 1
        existing_context_snapshot = raw_link.get("evidence_context_snapshot")
        existing_baseline_check = raw_link.get("evidence_baseline_check")
        try:
            existing_maintenance_version = (
                int(existing_baseline_check.get("maintenance_version") or 0)
                if isinstance(existing_baseline_check, dict)
                else 0
            )
        except (TypeError, ValueError):
            existing_maintenance_version = 0
        existing_check_reason = (
            str(existing_baseline_check.get("reason") or "").strip()
            if isinstance(existing_baseline_check, dict)
            else ""
        )
        existing_check_status = (
            str(existing_baseline_check.get("status") or "").strip()
            if isinstance(existing_baseline_check, dict)
            else ""
        )
        refresh_saved_issue = bool(
            isinstance(existing_baseline_check, dict)
            and (
                (
                    existing_check_reason in {"candidate", "source_changed", "location_changed"}
                    and existing_maintenance_version < RESEARCH_NOTE_EVIDENCE_MAINTENANCE_VERSION
                )
                or existing_check_status == "failed"
                or existing_check_reason in RESEARCH_NOTE_EVIDENCE_SYSTEM_RETRY_REASONS
            )
        )
        if existing_context_snapshot is not None and not refresh_existing and not refresh_saved_issue:
            record_result(source_index, raw_link, status="skipped", reason="already_present")
            continue
        verification = raw_link.get("evidence_verification")
        verification = verification if isinstance(verification, dict) else {}
        if str(verification.get("status") or "").strip().lower() == "invalid":
            record_result(source_index, raw_link, status="skipped", reason="invalid")
            continue
        md_path, unavailable_reason = _resolve_research_note_evidence_md_path(
            source_path_raw,
            md_root=md_root,
            pdf_root=pdf_root,
            db_dir=getattr(settings, "db_dir", None),
        )
        if md_path is None:
            record_result(
                source_index,
                raw_link,
                status="failed" if unavailable_reason == "verification_failed" else "skipped",
                reason=unavailable_reason or "verification_failed",
            )
            continue

        snapshot_fingerprint = (
            str(existing_context_snapshot.get("source_fingerprint") or "").strip()
            if isinstance(existing_context_snapshot, dict)
            else ""
        )
        saved_fingerprint = str(
            verification.get("source_fingerprint") or snapshot_fingerprint or ""
        ).strip()
        try:
            verified = build_research_note_evidence_context(
                md_path=md_path,
                source_path=source_path_raw,
                source_name=str(raw_link.get("source_name") or raw_link.get("label") or ""),
                heading_path=str(raw_link.get("heading_path") or ""),
                evidence_quote=str(raw_link.get("evidence_quote") or ""),
                block_id=str(raw_link.get("block_id") or ""),
                anchor_id=str(raw_link.get("anchor_id") or ""),
                anchor_kind=str(raw_link.get("anchor_kind") or ""),
                page_start=raw_link.get("page_start"),
                page_end=raw_link.get("page_end"),
                source_fingerprint=saved_fingerprint,
                saved_context_snapshot=existing_context_snapshot,
            )
        except Exception:
            record_result(source_index, raw_link, status="failed", reason="verification_failed")
            continue
        verified_status = str(verified.get("status") or "")
        verified_reason = str(verified.get("reason") or "")
        target = verified.get("target")
        snapshot = verified.get("context_snapshot")
        current_fingerprint = str(verified.get("source_fingerprint") or "")
        saved_block_id = str(raw_link.get("block_id") or "").strip()
        saved_anchor_id = str(raw_link.get("anchor_id") or "").strip()
        target_block_id = str(target.get("block_id") or "").strip() if isinstance(target, dict) else ""
        target_anchor_id = str(target.get("anchor_id") or "").strip() if isinstance(target, dict) else ""
        stable_locator_changed = bool(
            (saved_block_id and saved_block_id != target_block_id)
            or (saved_anchor_id and saved_anchor_id != target_anchor_id)
        )
        automatic_action = ""
        if (
            verified_status == "exact"
            and verified_reason in {
                "exact_block",
                "exact_anchor",
                "quote_relocated",
                "context_disambiguated",
            }
            and isinstance(target, dict)
            and isinstance(snapshot, dict)
        ):
            if verified_reason == "quote_relocated":
                automatic_action = "exact_quote_auto_relocated"
            elif verified_reason == "context_disambiguated":
                automatic_action = "saved_context_auto_disambiguated"
            elif bool(verified.get("source_changed")):
                automatic_action = "source_change_auto_verified"
            elif stable_locator_changed:
                automatic_action = "stable_locator_auto_aligned"
        if automatic_action:
            try:
                fingerprint_after_verification = source_content_fingerprint(md_path)
            except OSError:
                record_result(
                    source_index,
                    raw_link,
                    status="failed",
                    reason="source_changed_during_capture",
                    source_fingerprint=current_fingerprint,
                )
                continue
            if fingerprint_after_verification != current_fingerprint:
                record_result(
                    source_index,
                    raw_link,
                    status="failed",
                    reason="source_changed_during_capture",
                    source_fingerprint=current_fingerprint,
                )
                continue
            try:
                next_source_state = auto_resolve_research_note_source_state(
                    next_source_state,
                    source_index=source_index,
                    source_path=source_path_raw,
                    target=target,
                    source_fingerprint=current_fingerprint,
                    context_snapshot=snapshot,
                    match_reason=verified_reason,
                    action=automatic_action,
                    resolution_evidence=verified.get("context_disambiguation"),
                    resolved_at=checked_at,
                )
            except ValueError:
                fallback_reason = "source_changed" if bool(verified.get("source_changed")) else "location_changed"
                record_result(
                    source_index,
                    raw_link,
                    status="skipped",
                    reason=fallback_reason,
                    source_fingerprint=current_fingerprint,
                )
                continue
            record_result(
                source_index,
                raw_link,
                status="created",
                reason=automatic_action,
                source_fingerprint=current_fingerprint,
            )
            continue
        if bool(verified.get("source_changed")):
            record_result(
                source_index,
                raw_link,
                status="skipped",
                reason="source_changed",
                source_fingerprint=str(verified.get("source_fingerprint") or ""),
            )
            continue
        if verified_status != "exact":
            if verified_status == "candidate":
                reason = "candidate"
            elif verified_reason == "converted_markdown_missing":
                reason = "conversion_pending"
            else:
                reason = "verification_failed"
            record_result(
                source_index,
                raw_link,
                status="failed" if reason == "verification_failed" else "skipped",
                reason=reason,
                source_fingerprint=str(verified.get("source_fingerprint") or ""),
            )
            continue
        if verified_reason not in {"exact_block", "exact_anchor"}:
            record_result(
                source_index,
                raw_link,
                status="skipped",
                reason="location_changed",
                source_fingerprint=str(verified.get("source_fingerprint") or ""),
            )
            continue
        if not isinstance(target, dict) or not isinstance(snapshot, dict):
            record_result(
                source_index,
                raw_link,
                status="failed",
                reason="verification_failed",
                source_fingerprint=str(verified.get("source_fingerprint") or ""),
            )
            continue
        if (
            (saved_block_id and str(target.get("block_id") or "").strip() != saved_block_id)
            or (saved_anchor_id and str(target.get("anchor_id") or "").strip() != saved_anchor_id)
        ):
            record_result(
                source_index,
                raw_link,
                status="skipped",
                reason="location_changed",
                source_fingerprint=str(verified.get("source_fingerprint") or ""),
            )
            continue
        try:
            fingerprint_after_verification = source_content_fingerprint(md_path)
        except OSError:
            record_result(
                source_index,
                raw_link,
                status="failed",
                reason="source_changed_during_capture",
                source_fingerprint=current_fingerprint,
            )
            continue
        if fingerprint_after_verification != current_fingerprint:
            record_result(
                source_index,
                raw_link,
                status="failed",
                reason="source_changed_during_capture",
                source_fingerprint=current_fingerprint,
            )
            continue
        if existing_context_snapshot is not None:
            record_result(
                source_index,
                raw_link,
                status="skipped",
                reason="already_present",
                source_fingerprint=current_fingerprint,
            )
            continue
        try:
            next_source_state = capture_research_note_source_context_baseline(
                next_source_state,
                source_index=source_index,
                source_path=source_path_raw,
                target=target,
                source_fingerprint=current_fingerprint,
                context_snapshot=snapshot,
            )
        except ValueError:
            record_result(
                source_index,
                raw_link,
                status="failed",
                reason="verification_failed",
                source_fingerprint=current_fingerprint,
            )
            continue
        record_result(source_index, raw_link, status="created", reason="baseline_created")

    if next_source_state != source_state:
        record, conflicted = store.update_research_note_evidence_state(
            note_id,
            expected_revision=expected_revision,
            source_state=next_source_state,
        )
        if conflicted:
            raise HTTPException(409, "research note changed; reload before establishing evidence baselines")
        if record is None:
            raise HTTPException(409, "research note evidence baselines could not be saved")
    else:
        record = store.get_research_note(note_id)
        if record is None:
            raise HTTPException(404, "research note not found")
        if int(record.get("revision") or 1) != expected_revision:
            raise HTTPException(409, "research note changed; reload before establishing evidence baselines")
    return {"note": record, "summary": summary, "items": items}


@router.post("/chat/research-notes/{note_id}/evidence-context-baseline")
def capture_chat_research_note_evidence_context_baseline(
    note_id: str,
    body: ResearchNoteEvidenceBaselineBody,
):
    return _capture_chat_research_note_evidence_context_baseline(
        note_id,
        body.expected_revision,
    )


@router.post("/chat/research-notes/{note_id}/evidence-health")
def refresh_chat_research_note_evidence_health(
    note_id: str,
    body: ResearchNoteEvidenceBaselineBody,
):
    """Refresh all local evidence while persisting recoverable outcomes.

    Unlike the legacy baseline action, this pass also checks evidence that
    already has a saved context. Exact source moves and source revisions are
    resolved automatically; only outcomes that genuinely require a reader's
    judgment remain recorded as review decisions.
    """
    return _capture_chat_research_note_evidence_context_baseline(
        note_id,
        body.expected_revision,
        refresh_existing=True,
    )


def maintain_research_note_evidence_for_recovered_sources(
    *,
    source_paths: tuple[str, ...] | None,
    reason: str,
) -> dict[str, Any]:
    """Revalidate notes after source recovery without changing user note text."""
    store = get_chat_store()
    candidates = store.list_research_notes_for_source_paths(source_paths, limit=500)
    summary: dict[str, Any] = {
        "reason": str(reason or "source_recovered")[:240],
        "candidates": len(candidates),
        "processed": 0,
        "updated": 0,
        "resolved_links": 0,
        "decision_links": 0,
        "conflicted": 0,
        "errors": 0,
    }
    for candidate in candidates:
        note_id = str(candidate.get("id") or "").strip()
        if not note_id:
            continue
        result: dict[str, Any] | None = None
        for attempt in range(2):
            current = store.get_research_note(note_id)
            if current is None:
                break
            expected_revision = int(current.get("revision") or 1)
            try:
                result = _capture_chat_research_note_evidence_context_baseline(
                    note_id,
                    expected_revision,
                    source_path_filter=source_paths,
                    refresh_existing=True,
                )
                break
            except HTTPException as exc:
                if exc.status_code == 409 and attempt == 0:
                    continue
                if exc.status_code == 409:
                    summary["conflicted"] = int(summary["conflicted"]) + 1
                else:
                    summary["errors"] = int(summary["errors"]) + 1
                break
            except Exception:
                summary["errors"] = int(summary["errors"]) + 1
                break
        if result is None:
            continue
        result_summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
        if int(result_summary.get("total") or 0) <= 0:
            continue
        summary["processed"] = int(summary["processed"]) + 1
        record = result.get("note") if isinstance(result.get("note"), dict) else {}
        if int(record.get("revision") or 1) != int(candidate.get("revision") or 1):
            summary["updated"] = int(summary["updated"]) + 1
        summary["resolved_links"] = int(summary["resolved_links"]) + int(result_summary.get("created") or 0)
        reasons = result_summary.get("reasons") if isinstance(result_summary.get("reasons"), dict) else {}
        summary["decision_links"] = int(summary["decision_links"]) + sum(
            int(reasons.get(item) or 0)
            for item in ("candidate", "source_changed", "location_changed")
        )
    return summary


def migrate_research_note_sources_for_library_action(
    *,
    exact_path_migrations: dict[str, str],
    prefix_path_migrations: list[tuple[str, str]],
    reason: str,
    update_source_name: bool = True,
) -> dict[str, Any]:
    """Atomically move note evidence links for a library source change."""
    return get_chat_store().migrate_research_note_source_paths(
        exact_path_migrations=exact_path_migrations,
        prefix_path_migrations=prefix_path_migrations,
        reason=reason,
        update_source_name=update_source_name,
    )


def inspect_research_note_source_dependencies(
    *,
    exact_source_paths: list[str],
    prefix_source_paths: list[str],
) -> dict[str, Any]:
    """Return bounded note dependency details for a prospective library action."""
    return get_chat_store().summarize_research_note_source_dependencies(
        exact_source_paths=exact_source_paths,
        prefix_source_paths=prefix_source_paths,
    )


@router.post("/chat/research-notes/evidence-maintenance")
def maintain_chat_research_note_evidence(body: ResearchNoteEvidenceMaintenanceBody):
    """Run bounded system-owned evidence maintenance for note list summaries."""
    store = get_chat_store()
    started = time.monotonic()
    now = time.time()
    summary: dict[str, Any] = {
        "requested": len(body.notes),
        "processed": 0,
        "updated": 0,
        "deferred": 0,
        "conflicted": 0,
        "not_found": 0,
        "errors": 0,
        "resolved_links": 0,
        "decision_links": 0,
        "has_more": False,
    }
    notes: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for item_index, item in enumerate(body.notes):
        if item_index > 0 and time.monotonic() - started >= _RESEARCH_NOTE_EVIDENCE_MAINTENANCE_BUDGET_S:
            remaining = len(body.notes) - item_index
            summary["deferred"] = int(summary["deferred"]) + remaining
            summary["has_more"] = True
            items.extend(
                {"note_id": pending.note_id, "status": "budget_deferred"}
                for pending in body.notes[item_index:]
            )
            break
        note = store.get_research_note(item.note_id)
        if note is None:
            summary["not_found"] = int(summary["not_found"]) + 1
            items.append({"note_id": item.note_id, "status": "not_found"})
            continue
        current_revision = int(note.get("revision") or 1)
        if current_revision != item.expected_revision:
            summary["conflicted"] = int(summary["conflicted"]) + 1
            items.append({"note_id": item.note_id, "status": "conflicted"})
            continue
        source_state = note.get("source_state") if isinstance(note.get("source_state"), dict) else {}
        if not research_note_evidence_maintenance_due(source_state, now=now):
            summary["deferred"] = int(summary["deferred"]) + 1
            items.append({"note_id": item.note_id, "status": "not_due"})
            continue
        try:
            result = capture_chat_research_note_evidence_context_baseline(
                item.note_id,
                ResearchNoteEvidenceBaselineBody(expected_revision=item.expected_revision),
            )
        except HTTPException as exc:
            if exc.status_code == 409:
                summary["conflicted"] = int(summary["conflicted"]) + 1
                status = "conflicted"
            elif exc.status_code == 404:
                summary["not_found"] = int(summary["not_found"]) + 1
                status = "not_found"
            else:
                summary["errors"] = int(summary["errors"]) + 1
                summary["has_more"] = True
                status = "system_deferred"
            items.append({"note_id": item.note_id, "status": status})
            continue
        record = result["note"]
        result_summary = result["summary"]
        summary["processed"] = int(summary["processed"]) + 1
        if int(record.get("revision") or 1) != item.expected_revision:
            summary["updated"] = int(summary["updated"]) + 1
        summary["resolved_links"] = int(summary["resolved_links"]) + int(result_summary.get("created") or 0)
        reasons = result_summary.get("reasons") if isinstance(result_summary.get("reasons"), dict) else {}
        summary["decision_links"] = int(summary["decision_links"]) + sum(
            int(reasons.get(reason) or 0)
            for reason in ("candidate", "source_changed", "location_changed")
        )
        notes.append({**record, "content_markdown": ""})
        items.append({"note_id": item.note_id, "status": "processed"})
    return {"notes": notes, "summary": summary, "items": items}


@router.post("/chat/research-notes/{note_id}/evidence-repair")
def repair_chat_research_note_evidence(note_id: str, body: ResearchNoteEvidenceRepairBody):
    if not body.candidate_block_id and not body.candidate_anchor_id:
        raise HTTPException(422, "candidate block or anchor required")
    if not body.candidate_evidence_quote or not body.source_fingerprint.startswith("sha256:"):
        raise HTTPException(422, "verified candidate text and source fingerprint required")
    store = get_chat_store()
    note = store.get_research_note(note_id)
    if note is None:
        raise HTTPException(404, "research note not found")

    source_path = _resolve_allowed_reader_source_path(body.source_path)
    try:
        settings = get_settings()
        md_path = _resolve_paper_guide_md_path(
            source_path,
            md_root=_md_dir(),
            db_dir=getattr(settings, "db_dir", None),
            pdf_root=_pdf_dir(),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, "library directories unavailable") from exc
    if md_path is None:
        raise HTTPException(409, "converted source changed; verify the candidate again")

    links = (
        note.get("source_state", {}).get("links", [])
        if isinstance(note.get("source_state"), dict)
        else []
    )
    saved_link = (
        links[body.source_index]
        if isinstance(links, list)
        and 0 <= body.source_index < len(links)
        and isinstance(links[body.source_index], dict)
        else {}
    )
    known_fingerprints = {
        str(container.get("source_fingerprint") or "").strip()
        for container in (
            saved_link.get("evidence_verification"),
            saved_link.get("evidence_context_snapshot"),
            saved_link.get("evidence_baseline_check"),
        )
        if isinstance(container, dict)
        and str(container.get("source_fingerprint") or "").strip().startswith("sha256:")
    }

    try:
        verified = build_research_note_evidence_context(
            md_path=md_path,
            source_path=body.source_path,
            evidence_quote=body.candidate_evidence_quote,
            block_id=body.candidate_block_id,
            anchor_id=body.candidate_anchor_id,
            anchor_kind=body.candidate_anchor_kind,
        )
    except Exception as exc:
        raise HTTPException(500, "research note evidence repair verification failed") from exc

    try:
        fingerprint_after_verification = source_content_fingerprint(md_path)
    except OSError as exc:
        raise HTTPException(409, "converted source changed; verify the candidate again") from exc
    verified_fingerprint = str(verified.get("source_fingerprint") or "").strip()
    if verified_fingerprint != fingerprint_after_verification:
        raise HTTPException(409, "converted source changed during verification")
    if (
        body.source_fingerprint != fingerprint_after_verification
        and body.source_fingerprint not in known_fingerprints
    ):
        raise HTTPException(409, "candidate source version is no longer current")
    target = verified.get("target")
    if str(verified.get("status") or "") != "exact" or not isinstance(target, dict):
        raise HTTPException(409, "candidate now requires a new evidence choice")
    verification_reason = str(verified.get("reason") or "").strip()
    if verification_reason not in {"exact_block", "exact_anchor", "quote_relocated"}:
        raise HTTPException(409, "candidate now requires a new evidence choice")
    if verification_reason != "quote_relocated":
        if body.candidate_block_id and str(target.get("block_id") or "") != body.candidate_block_id:
            raise HTTPException(409, "candidate block changed during verification")
        if body.candidate_anchor_id and str(target.get("anchor_id") or "") != body.candidate_anchor_id:
            raise HTTPException(409, "candidate anchor changed during verification")

    try:
        source_state = repair_research_note_source_state(
            note.get("source_state") if isinstance(note.get("source_state"), dict) else {},
            source_index=body.source_index,
            source_path=body.source_path,
            capture_id=body.capture_id,
            old_block_id=body.old_block_id,
            old_anchor_id=body.old_anchor_id,
            old_evidence_quote=body.old_evidence_quote,
            target=target,
            source_fingerprint=fingerprint_after_verification,
            context_snapshot=(
                verified.get("context_snapshot")
                if isinstance(verified.get("context_snapshot"), dict)
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc

    record, conflicted = store.update_research_note(
        note_id,
        expected_revision=int(note.get("revision") or 1),
        source_state=source_state,
    )
    if conflicted:
        latest_note = store.get_research_note(note_id)
        if latest_note is None:
            raise HTTPException(404, "research note not found")
        try:
            if source_content_fingerprint(md_path) != fingerprint_after_verification:
                raise HTTPException(409, "converted source changed during repair")
            source_state = repair_research_note_source_state(
                latest_note.get("source_state") if isinstance(latest_note.get("source_state"), dict) else {},
                source_index=body.source_index,
                source_path=body.source_path,
                capture_id=body.capture_id,
                old_block_id=body.old_block_id,
                old_anchor_id=body.old_anchor_id,
                old_evidence_quote=body.old_evidence_quote,
                target=target,
                source_fingerprint=fingerprint_after_verification,
                context_snapshot=(
                    verified.get("context_snapshot")
                    if isinstance(verified.get("context_snapshot"), dict)
                    else None
                ),
            )
        except HTTPException:
            raise
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        record, conflicted = store.update_research_note(
            note_id,
            expected_revision=int(latest_note.get("revision") or 1),
            source_state=source_state,
        )
        if conflicted:
            raise HTTPException(409, "research note changed during repair")
    if record is None:
        raise HTTPException(404, "research note not found")
    return record


@router.post("/chat/research-notes/{note_id}/evidence-review")
def review_chat_research_note_evidence(note_id: str, body: ResearchNoteEvidenceReviewBody):
    if not body.current_block_id and not body.current_anchor_id:
        raise HTTPException(422, "current evidence block or anchor required")
    if (
        not body.expected_source_fingerprint.startswith("sha256:")
        or not body.source_fingerprint.startswith("sha256:")
    ):
        raise HTTPException(422, "saved and current source fingerprints required")
    store = get_chat_store()
    note = store.get_research_note(note_id)
    if note is None:
        raise HTTPException(404, "research note not found")

    source_path = _resolve_allowed_reader_source_path(body.source_path)
    try:
        settings = get_settings()
        md_path = _resolve_paper_guide_md_path(
            source_path,
            md_root=_md_dir(),
            db_dir=getattr(settings, "db_dir", None),
            pdf_root=_pdf_dir(),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, "library directories unavailable") from exc
    if md_path is None:
        raise HTTPException(409, "converted source changed; review the evidence again")

    try:
        verified = build_research_note_evidence_context(
            md_path=md_path,
            source_path=body.source_path,
            evidence_quote=body.current_evidence_quote,
            block_id=body.current_block_id,
            anchor_id=body.current_anchor_id,
            anchor_kind=body.current_anchor_kind,
        )
    except Exception as exc:
        raise HTTPException(500, "research note evidence review verification failed") from exc
    try:
        fingerprint_after_verification = source_content_fingerprint(md_path)
    except OSError as exc:
        raise HTTPException(409, "converted source changed; review the evidence again") from exc
    if (
        str(verified.get("source_fingerprint") or "") != body.source_fingerprint
        or fingerprint_after_verification != body.source_fingerprint
    ):
        raise HTTPException(409, "converted source changed; review the evidence again")
    target = verified.get("target")
    if str(verified.get("status") or "") != "exact" or not isinstance(target, dict):
        raise HTTPException(409, "evidence is no longer at the reviewed source location")
    if str(verified.get("reason") or "") not in {"exact_block", "exact_anchor"}:
        raise HTTPException(409, "evidence location changed; use locator repair")
    if body.current_block_id and str(target.get("block_id") or "") != body.current_block_id:
        raise HTTPException(409, "evidence block changed; review it again")
    if body.current_anchor_id and str(target.get("anchor_id") or "") != body.current_anchor_id:
        raise HTTPException(409, "evidence anchor changed; review it again")

    try:
        source_state = review_research_note_source_state(
            note.get("source_state") if isinstance(note.get("source_state"), dict) else {},
            source_index=body.source_index,
            source_path=body.source_path,
            decision=body.decision,
            capture_id=body.capture_id,
            old_block_id=body.old_block_id,
            old_anchor_id=body.old_anchor_id,
            old_evidence_quote=body.old_evidence_quote,
            expected_source_fingerprint=body.expected_source_fingerprint,
            target=target,
            source_fingerprint=body.source_fingerprint,
            context_snapshot=(
                verified.get("context_snapshot")
                if isinstance(verified.get("context_snapshot"), dict)
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc

    record, conflicted = store.update_research_note(
        note_id,
        expected_revision=int(note.get("revision") or 1),
        source_state=source_state,
    )
    if conflicted:
        raise HTTPException(409, "research note changed; review the evidence again")
    if record is None:
        raise HTTPException(404, "research note not found")
    return record


@router.get("/chat/research-notes")
def list_chat_research_notes(
    project_id: str | None = Query(None, max_length=120),
    limit: int = Query(100, ge=1, le=500),
    scope: str = Query("context", pattern="^(context|all)$"),
    query: str = Query("", max_length=240),
    archived: str = Query("active", pattern="^(active|archived|all)$"),
):
    archived_filter = None if archived == "all" else archived == "archived"
    return get_chat_store().list_research_notes(
        project_id=project_id,
        limit=limit,
        scope=scope,
        query=query,
        archived=archived_filter,
    )


@router.post("/chat/research-notes")
def create_chat_research_note(body: ResearchNoteCreateBody):
    record = get_chat_store().create_research_note(
        title=body.title,
        content_markdown=body.content_markdown,
        project_id=body.project_id,
        source_conv_id=body.source_conv_id,
        source_state=body.source_state,
        tags=body.tags,
        pinned=body.pinned,
        archived=body.archived,
    )
    if record is None:
        raise HTTPException(404, "research note scope not found")
    return record


@router.get("/chat/research-notes/{note_id}")
def get_chat_research_note(note_id: str):
    record = get_chat_store().get_research_note(note_id)
    if record is None:
        raise HTTPException(404, "research note not found")
    return record


@router.patch("/chat/research-notes/{note_id}")
def update_chat_research_note(note_id: str, body: ResearchNoteUpdateBody):
    fields_set = body.model_fields_set
    mutable_fields = {
        "title", "content_markdown", "source_state", "project_id", "tags", "pinned", "archived"
    }
    if not fields_set.intersection(mutable_fields):
        raise HTTPException(400, "research note update required")
    record, conflicted = get_chat_store().update_research_note(
        note_id,
        expected_revision=body.expected_revision,
        title=body.title,
        content_markdown=body.content_markdown,
        source_state=body.source_state,
        tags=body.tags,
        pinned=body.pinned,
        archived=body.archived,
        project_id=body.project_id,
        project_id_is_set="project_id" in fields_set,
    )
    if record is None:
        raise HTTPException(404, "research note not found")
    if conflicted:
        raise HTTPException(409, "research note revision conflict")
    return record


@router.delete("/chat/research-notes/{note_id}")
def delete_chat_research_note(note_id: str):
    store = get_chat_store()
    record = store.get_research_note(note_id)
    if record is None:
        raise HTTPException(404, "research note not found")
    auto_backup = _dangerous_auto_snapshot(
        "chat_research_note_delete",
        label=note_id,
        metadata={
            "research_note_id": note_id,
            "project_id": str(record.get("project_id") or ""),
            "source_conv_id": str(record.get("source_conv_id") or ""),
        },
    )
    if not store.delete_research_note(note_id):
        raise HTTPException(404, "research note not found")
    return {"ok": True, "auto_backup": auto_backup}


@router.get("/chat/uploads/image")
def get_chat_upload_image(path: str):
    verified = resolve_verified_image_file_under_roots(path, [_chat_image_dir()])
    if verified is None:
        raise HTTPException(404, "image not found")
    resolved, media_type = verified
    return FileResponse(str(resolved), media_type=media_type, filename=resolved.name)


@router.get("/chat/uploads/status")
def get_chat_upload_status(job_ids: str = ""):
    wanted = [str(x or "").strip() for x in str(job_ids or "").split(",") if str(x or "").strip()]
    if not wanted:
        return {"items": []}
    items: list[dict] = []
    with _CHAT_UPLOAD_JOB_LOCK:
        _prune_chat_upload_jobs_locked()
        for job_id in wanted:
            rec = _CHAT_UPLOAD_JOBS.get(job_id)
            if not isinstance(rec, dict):
                continue
            items.append(_chat_pdf_ingest_status_payload(job_id, rec))
    return {"items": items}


@router.post("/chat/uploads/cancel", dependencies=[Depends(require_management_api)])
def cancel_chat_upload_job(body: UploadJobBody):
    rec = _cancel_chat_pdf_ingest_job(str(body.job_id or "").strip())
    if rec is None:
        raise HTTPException(404, "upload job not found")
    return {"item": _chat_pdf_ingest_status_payload(str(body.job_id or "").strip(), rec)}


@router.post("/chat/uploads/retry", dependencies=[Depends(require_management_api)])
def retry_chat_upload_job(body: UploadJobBody):
    job_id = str(body.job_id or "").strip()
    if not job_id:
        raise HTTPException(400, "job_id required")
    try:
        rec = _retry_chat_pdf_ingest_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    if rec is None:
        raise HTTPException(404, "upload job not found")
    new_job_id = str(rec.get("job_id") or "")
    return {"item": _chat_pdf_ingest_status_payload(new_job_id, rec)}


@router.post("/chat/uploads/quality/retry", dependencies=[Depends(require_management_api)])
def retry_chat_upload_quality_job(body: UploadJobBody):
    job_id = str(body.job_id or "").strip()
    if not job_id:
        raise HTTPException(400, "job_id required")
    try:
        rec = _retry_chat_pdf_quality_refine_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    if rec is None:
        raise HTTPException(404, "upload job not found")
    return {"item": _chat_pdf_ingest_status_payload(job_id, rec)}


@router.post("/chat/uploads", dependencies=[Depends(require_management_api)])
async def upload_chat_files(
    files: list[UploadFile] = File(...),
    quick_ingest: bool = Form(True),
    speed_mode: str = Form("balanced"),
    conv_id: str = Form(""),
):
    results: list[dict] = []
    seen_sha1: set[str] = set()
    conv_id_norm = str(conv_id or "").strip()
    settings = get_settings()
    uploads = list(files or [])
    if len(uploads) > max_chat_upload_files(settings):
        raise HTTPException(413, "too many uploaded files")
    pdf_limit = max_pdf_upload_bytes(settings)
    image_limit = max_image_upload_bytes(settings)

    for up in uploads:
        raw_name = str(getattr(up, "filename", "") or "").strip()
        raw_mime = str(getattr(up, "content_type", "") or "").strip().lower()
        suffix = Path(raw_name).suffix.lower()
        claimed_pdf = bool((suffix == ".pdf") or (raw_mime == "application/pdf"))
        claimed_image = bool(_claimed_image_ext(raw_name, raw_mime))
        read_limit = pdf_limit if claimed_pdf else (image_limit if claimed_image else max(pdf_limit, image_limit))
        try:
            data = await read_upload_limited(
                up,
                max_bytes=read_limit,
                label=raw_name or "chat upload",
            )
        except HTTPException as exc:
            if exc.status_code == 413:
                raise
            results.append({
                "kind": "unknown",
                "status": "error",
                "name": raw_name or "upload",
                "error": str(exc.detail or "failed to read upload"),
            })
            continue
        if not data:
            results.append({
                "kind": "unknown",
                "status": "error",
                "name": raw_name or "upload",
                "error": "empty upload",
            })
            continue

        sha1 = hashlib.sha1(data).hexdigest()
        if sha1 in seen_sha1:
            results.append({
                "kind": "unknown",
                "status": "duplicate",
                "name": raw_name or "upload",
                "sha1": sha1,
            })
            continue
        seen_sha1.add(sha1)

        is_pdf = bool(claimed_pdf or is_probably_pdf(data))
        detected_image_ext = _sniff_image_ext(data)
        is_image = bool(claimed_image or detected_image_ext)

        if is_image and (not is_pdf):
            if (not claimed_image) and len(data) > image_limit:
                raise HTTPException(413, f"{raw_name or 'image'} exceeds the {image_limit} byte upload limit")
            if not detected_image_ext:
                results.append({
                    "kind": "image",
                    "status": "error",
                    "name": raw_name or "image",
                    "sha1": sha1,
                    "error": "invalid image file",
                })
                continue
            try:
                results.append(_save_chat_image(raw_name=raw_name, data=data, sha1=sha1))
            except Exception as exc:
                results.append({
                    "kind": "image",
                    "status": "error",
                    "name": raw_name or "image",
                    "sha1": sha1,
                    "error": str(exc),
                })
            continue

        if is_pdf:
            if not is_probably_pdf(data):
                results.append({
                    "kind": "pdf",
                    "status": "error",
                    "name": raw_name or "upload.pdf",
                    "sha1": sha1,
                    "error": "invalid PDF file",
                })
                continue
            try:
                saved = save_pdf_to_library(file_name=raw_name or "upload.pdf", data=data, fast_mode=True)
                result = {
                    "kind": "pdf",
                    "status": "duplicate" if saved.get("duplicate") else "saved",
                    "name": str(saved.get("name") or raw_name or "upload.pdf"),
                    "sha1": sha1,
                    "path": str(saved.get("path") or ""),
                    "duplicate": bool(saved.get("duplicate")),
                    "existing": str(saved.get("existing") or ""),
                    "ready": False,
                    "ingest_status": "idle",
                    "quality_status": "none",
                    "quality_stage": "",
                    "quality_error": "",
                }
                if (not saved.get("duplicate")) and quick_ingest:
                    pdf_path = Path(str(saved.get("path") or "")).expanduser()
                    if _path_exists(pdf_path):
                        job_id = _start_chat_pdf_ingest_job(
                            pdf_path=pdf_path,
                            speed_mode=speed_mode,
                            display_name=str(result.get("name") or pdf_path.name),
                            sha1=sha1,
                            conv_id=conv_id_norm,
                        )
                        result["ingest_job_id"] = job_id
                        result["ingest_status"] = "renaming"
                        if _speed_mode_needs_quality_refine(speed_mode):
                            result["quality_status"] = "pending"
                            result["quality_stage"] = "pending"
                    else:
                        result["status"] = "error"
                        result["ingest_status"] = "error"
                        result["error"] = "pdf saved but ingest job not started"
                else:
                    result["ready"] = bool(saved.get("duplicate"))
                    result["ingest_status"] = "ready" if bool(saved.get("duplicate")) else "idle"
                    result["quality_status"] = "none"
                    if bool(saved.get("duplicate")):
                        _bind_pdf_source_to_conversation(
                            conv_id=conv_id_norm,
                            source_path=str(saved.get("path") or ""),
                            source_name=str(saved.get("name") or raw_name or "upload.pdf"),
                        )
                results.append(result)
            except Exception as exc:
                results.append({
                    "kind": "pdf",
                    "status": "error",
                    "name": raw_name or "upload.pdf",
                    "sha1": sha1,
                    "error": str(exc),
                })
            continue

        results.append({
            "kind": "unknown",
            "status": "unsupported",
            "name": raw_name or "upload",
            "sha1": sha1,
            "mime": raw_mime,
            "error": "unsupported file type",
        })

    return {"items": results}


@router.post("/reader/sessions")
def create_reader_session(body: ReaderSessionCreateBody):
    requested_source_path = str(
        body.payload.get("sourcePath") or body.payload.get("source_path") or ""
    ).strip()
    payload = _normalize_reader_session_payload(body.payload, require_allowed_source=True)
    if _is_public_reference_source_id(requested_source_path):
        payload["sourcePath"] = requested_source_path
    source_path = str(payload.get("sourcePath") or "").strip()
    if not source_path:
        raise HTTPException(400, "reader sourcePath required")
    title = str(body.title or payload.get("sourceName") or Path(source_path).name).strip()
    return _reader_session_store().create(
        payload,
        state=body.state,
        title=title,
        conversation_id=body.conversation_id,
        message_id=body.message_id,
    )


@router.get("/reader/sessions/{session_id}")
def get_reader_session(session_id: str):
    record = _reader_session_store().get(session_id)
    if record is None:
        raise HTTPException(404, "reader session not found")
    return record


@router.patch("/reader/sessions/{session_id}/state")
def update_reader_session_state(session_id: str, body: ReaderSessionStatePatchBody):
    record = _reader_session_store().update_state(session_id, body.state)
    if record is None:
        raise HTTPException(404, "reader session not found")
    return record


@router.get("/conversations/{conv_id}/reader-state")
def get_conversation_reader_state(conv_id: str, source_path: str = Query("")):
    raw_src = str(source_path or "").strip()
    src = _resolve_reader_state_source_path(source_path)
    store = get_chat_store()
    if store.get_conversation(conv_id) is None:
        raise HTTPException(404, "conversation not found")
    record = store.get_conversation_reader_state(conv_id, src)
    if record and (record.get("state") or raw_src == src):
        return _public_reader_state_record(record, source_path=raw_src)
    if raw_src and raw_src != src:
        legacy = store.get_conversation_reader_state(conv_id, raw_src)
        legacy_state = legacy.get("state") if isinstance(legacy, dict) else {}
        if isinstance(legacy_state, dict) and legacy_state:
            migrated = store.patch_conversation_reader_state(conv_id, src, legacy_state)
            return _public_reader_state_record(
                migrated or {**legacy, "source_path": src},
                source_path=raw_src,
            )
    return _public_reader_state_record(record, source_path=raw_src)


@router.patch("/conversations/{conv_id}/reader-state")
def patch_conversation_reader_state(
    conv_id: str,
    body: ConversationReaderStatePatchBody,
    source_path: str = Query(""),
):
    raw_src = str(source_path or "").strip()
    src = _resolve_reader_state_source_path(source_path)
    record = get_chat_store().patch_conversation_reader_state(conv_id, src, body.state)
    if record is None:
        raise HTTPException(404, "conversation not found")
    return _public_reader_state_record(record, source_path=raw_src)


@router.get("/conversations/{conv_id}/research-state")
def get_conversation_research_state(conv_id: str):
    record = get_chat_store().get_conversation_research_state(conv_id)
    if record is None:
        raise HTTPException(404, "conversation not found")
    return record


@router.patch("/conversations/{conv_id}/research-state")
def patch_conversation_research_state(conv_id: str, body: ConversationResearchStatePatchBody):
    record = get_chat_store().patch_conversation_research_state(conv_id, body.state)
    if record is None:
        raise HTTPException(404, "conversation not found")
    return record


@router.get("/projects")
def list_projects():
    return get_chat_store().list_projects()


@router.get("/sidebar")
def get_sidebar(limit: int = 80, include_archived: bool = False):
    lim = max(1, min(300, int(limit or 80)))
    return get_chat_store().sidebar_snapshot(limit=lim, include_archived=bool(include_archived))


@router.post("/projects")
def create_project(body: CreateProjectBody):
    project_id = get_chat_store().create_project(body.name)
    return {"id": project_id}


@router.patch("/projects/{project_id}")
def rename_project(project_id: str, body: RenameProjectBody):
    ok = get_chat_store().rename_project(project_id, body.name)
    if not ok:
        raise HTTPException(404, "project not found")
    return {"ok": True}


@router.delete("/projects/{project_id}")
def delete_project(project_id: str):
    store = get_chat_store()
    if store.get_project(project_id) is None:
        raise HTTPException(404, "project not found")
    auto_backup = _dangerous_auto_snapshot(
        "chat_project_delete",
        label=project_id,
        metadata={"project_id": project_id},
    )
    ok = store.delete_project(project_id)
    if not ok:
        raise HTTPException(404, "project not found")
    return {"ok": True, "auto_backup": auto_backup}


@router.get("/chat/citation-shelf")
def get_citation_shelf(
    conv_id: str | None = Query(None),
    project_id: str | None = Query(None),
    scope: str = Query("project"),
):
    record = get_chat_store().get_citation_shelf(
        conv_id=conv_id,
        project_id=project_id,
        scope=scope,
    )
    if record is None:
        raise HTTPException(404, "conversation not found")
    return record


@router.patch("/chat/citation-shelf")
def save_citation_shelf(
    body: CitationShelfBody,
    conv_id: str | None = Query(None),
    project_id: str | None = Query(None),
    scope: str = Query("project"),
):
    resolved_scope = str(body.scope or scope or "project").strip() or "project"
    resolved_project_id = body.project_id if body.project_id is not None else project_id
    record = get_chat_store().save_citation_shelf(
        conv_id=conv_id,
        project_id=resolved_project_id,
        scope=resolved_scope,
        items=body.items,
        open=body.open,
        allow_empty_overwrite=body.allow_empty_overwrite,
        expected_revision=body.expected_revision,
        mutation_id=body.mutation_id,
        mutations=body.mutations,
    )
    if record is None:
        raise HTTPException(404, "conversation not found")
    return record


@router.post("/chat/citation-shelf/items")
def append_citation_shelf_item(
    body: CitationShelfAppendBody,
    conv_id: str | None = Query(None),
    project_id: str | None = Query(None),
    scope: str = Query("project"),
):
    resolved_scope = str(body.scope or scope or "project").strip() or "project"
    resolved_project_id = body.project_id if body.project_id is not None else project_id
    record = get_chat_store().append_citation_shelf_item(
        conv_id=conv_id,
        project_id=resolved_project_id,
        scope=resolved_scope,
        item=body.item,
        open=body.open,
    )
    if record is None:
        raise HTTPException(404, "conversation not found")
    return record


@router.delete("/chat/citation-shelf")
def delete_citation_shelf(
    conv_id: str | None = Query(None),
    project_id: str | None = Query(None),
    scope: str = Query("project"),
):
    store = get_chat_store()
    if conv_id and store.get_conversation(conv_id) is None:
        raise HTTPException(404, "conversation not found")
    auto_backup = _dangerous_auto_snapshot(
        "chat_citation_shelf_delete",
        label=str(scope or "project"),
        metadata={"conv_id": conv_id or "", "project_id": project_id or "", "scope": scope},
    )
    record = store.delete_citation_shelf(
        conv_id=conv_id,
        project_id=project_id,
        scope=scope,
    )
    if record is None:
        raise HTTPException(404, "conversation not found")
    record["auto_backup"] = auto_backup
    return record


@router.get("/conversations")
def list_conversations(limit: int = 80, project_id: str | None = None, include_archived: bool = False):
    pid = project_id
    if isinstance(pid, str):
        pid = pid.strip() or None
    lim = max(1, min(300, int(limit or 80)))
    return get_chat_store().list_conversations(
        project_id=pid,
        limit=lim,
        include_archived=bool(include_archived),
    )


@router.post("/conversations")
def create_conversation(body: CreateConvBody):
    project_id = body.project_id
    if isinstance(project_id, str):
        project_id = project_id.strip() or None
    mode = str(body.mode or "").strip() or "normal"
    bound_source_path = str(body.bound_source_path or "").strip()
    bound_source_name = str(body.bound_source_name or "").strip()
    source_ready = bool(body.bound_source_ready)
    if bound_source_path:
        bound_source_path = _resolve_allowed_paper_guide_source_path(bound_source_path)
    store = get_chat_store()
    if project_id and store.get_project(project_id) is None:
        raise HTTPException(404, "project not found")
    conv_id = store.create_conversation(
        body.title,
        project_id=project_id,
        mode=mode,
        bound_source_path=bound_source_path,
        bound_source_name=bound_source_name,
        bound_source_ready=source_ready,
    )
    _kickoff_paper_guide_prefetch_if_needed(
        mode=mode,
        source_path=bound_source_path,
        source_name=bound_source_name,
        source_ready=source_ready,
    )
    return {"id": conv_id}


@router.get("/conversations/search")
def search_conversations(
    q: str = Query("", max_length=_CHAT_TITLE_MAX_CHARS),
    project_id: str | None = Query(None, max_length=120),
    include_archived: bool = True,
    limit: int = Query(20, ge=1, le=50),
):
    clean_q = str(q or "").strip()
    pid = str(project_id).strip() or None if isinstance(project_id, str) else None
    if not clean_q:
        return {"query": "", "items": []}
    items = get_chat_store().search_conversations(
        clean_q,
        project_id=pid,
        include_archived=bool(include_archived),
        limit=int(limit or 20),
    )
    return {"query": clean_q, "items": items}


@router.get("/conversations/{conv_id}")
def get_conversation(conv_id: str):
    conv = get_chat_store().get_conversation(conv_id)
    if conv is None:
        raise HTTPException(404, "conversation not found")
    _kickoff_paper_guide_prefetch_if_needed(
        mode=str(conv.get("mode") or ""),
        source_path=str(conv.get("bound_source_path") or ""),
        source_name=str(conv.get("bound_source_name") or ""),
        source_ready=_coerce_bool_flag(conv.get("bound_source_ready")),
    )
    return conv


def _merge_cached_reference_render_payload(conv_id: str, refs_by_user: dict) -> dict:
    merged: dict = dict(refs_by_user or {}) if isinstance(refs_by_user, dict) else {}
    try:
        from api.routers.references import _get_compatible_cached_conversation_refs_payload

        cached = _get_compatible_cached_conversation_refs_payload(
            conv_id=conv_id,
            refs=merged,
        )
    except Exception:
        cached = None
    if not isinstance(cached, dict):
        return merged
    for raw_key, pack in cached.items():
        if not isinstance(pack, dict):
            continue
        try:
            key = int(raw_key)
        except Exception:
            continue
        if key <= 0:
            continue
        current = merged.get(key) or merged.get(str(key))
        if isinstance(current, dict):
            next_pack = dict(current)
            next_pack["rendered_payload"] = pack
            merged[key] = next_pack
        else:
            merged[key] = pack
    return merged


@router.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: str):
    store = get_chat_store()
    if store.get_conversation(conv_id) is None:
        raise HTTPException(404, "conversation not found")
    auto_backup = _dangerous_auto_snapshot(
        "chat_conversation_delete",
        label=conv_id,
        metadata={"conv_id": conv_id},
    )
    ok = store.delete_conversation(conv_id)
    if not ok:
        raise HTTPException(404, "conversation not found")
    return {"ok": True, "auto_backup": auto_backup}


@router.get("/conversations/{conv_id}/messages")
def get_messages(conv_id: str, limit: int | None = None, render_packet_only: int | None = None):
    store = get_chat_store()
    messages = [_normalize_message_attachments(msg) for msg in store.get_messages(conv_id, limit=limit)]
    messages = _recover_stale_live_assistant_messages(messages, store)
    refs_by_user = _merge_cached_reference_render_payload(conv_id, store.list_message_refs(conv_id) or {})
    conv = store.get_conversation(conv_id) or {}
    mode = str(conv.get("mode") or "").strip().lower()
    # Default: enable in paper-guide conversations so frontend can exercise contract-first mode.
    # If query param is provided, it is treated as an explicit override (0 disables).
    render_packet_flag = (
        bool(int(render_packet_only or 0))
        if render_packet_only is not None
        else (mode == "paper_guide")
    )
    return enrich_messages_with_reference_render(
        messages,
        refs_by_user,
        conv_id=conv_id,
        chat_store=store,
        render_packet_only=render_packet_flag,
    )


@router.get("/conversations/{conv_id}/messages_page")
def get_messages_page(conv_id: str, limit: int = 24, before_id: int | None = None, render_packet_only: int | None = None):
    store = get_chat_store()
    messages, has_more_before, oldest_loaded_id, newest_loaded_id = store.get_messages_page(
        conv_id,
        limit=limit,
        before_id=before_id,
    )
    refs_by_user = _merge_cached_reference_render_payload(conv_id, store.list_message_refs(conv_id) or {})
    conv = store.get_conversation(conv_id) or {}
    mode = str(conv.get("mode") or "").strip().lower()
    render_packet_flag = (
        bool(int(render_packet_only or 0))
        if render_packet_only is not None
        else (mode == "paper_guide")
    )
    rendered = enrich_messages_with_reference_render(
        _recover_stale_live_assistant_messages([_normalize_message_attachments(msg) for msg in messages], store),
        refs_by_user,
        conv_id=conv_id,
        chat_store=store,
        render_packet_only=render_packet_flag,
    )
    return {
        "messages": rendered,
        "has_more_before": bool(has_more_before),
        "oldest_loaded_id": oldest_loaded_id,
        "newest_loaded_id": newest_loaded_id,
    }


@router.get("/messages/{msg_id}/agent-trace")
def get_message_agent_trace(msg_id: int, conv_id: str = Query("")):
    store = get_chat_store()
    msg = store.get_message(msg_id)
    if msg is None:
        raise HTTPException(404, "message not found")
    conv_id_expected = str(conv_id or "").strip()
    conv_id_actual = str(msg.get("conv_id") or "").strip()
    if conv_id_expected and conv_id_expected != conv_id_actual:
        raise HTTPException(404, "message not found")

    meta = msg.get("meta") if isinstance(msg.get("meta"), dict) else {}
    trace = meta.get("agent_trace") if isinstance(meta.get("agent_trace"), dict) else {}
    if not trace:
        return {
            "message_id": int(msg_id),
            "conv_id": conv_id_actual,
            "available": False,
            "agent_trace": {},
            "summary": {"available": False},
        }
    validation = validate_agent_trace(trace)
    return {
        "message_id": int(msg_id),
        "conv_id": conv_id_actual,
        "available": True,
        "agent_trace": trace,
        "summary": _agent_trace_audit_summary(trace, validation),
        "schema_errors": list(validation.get("errors") or [])[:8],
    }


def _settings_without_llm_keys(settings: Any) -> Any:
    if is_dataclass(settings):
        return replace(
            settings,
            text_api_key=None,
            vision_api_key=None,
            auto_route=False,
            query_expansion_enabled=False,
            agent_web_search_enabled=False,
            agent_web_search_api_key=None,
        )
    ns = SimpleNamespace(**dict(getattr(settings, "__dict__", {}) or {}))
    ns.text_api_key = None
    ns.vision_api_key = None
    ns.api_key = None
    ns.auto_route = False
    ns.query_expansion_enabled = False
    ns.agent_web_search_enabled = False
    ns.agent_web_search_api_key = None
    return ns


def _is_default_conversation_title(raw_title: str) -> bool:
    clean = " ".join(str(raw_title or "").split()).strip()
    if not clean:
        return True
    low = clean.lower()
    if clean in {"新会话", "新对话"} or low in {"new chat", "new conversation"}:
        return True
    return clean.startswith("新会话 ·") or low.startswith("new conversation ·")


@router.post("/conversations/{conv_id}/messages")
def append_message(conv_id: str, body: AppendMsgBody):
    store = get_chat_store()
    if store.get_conversation(conv_id) is None:
        raise HTTPException(404, "conversation not found")
    msg_id = store.append_message(conv_id, body.role, body.content)
    return {"id": msg_id}


def _build_local_evidence_system_a_plan(hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    numbered_hits: list[dict[str, Any]] = []
    slots: list[dict[str, Any]] = []
    canonical_paths: list[str] = []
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
            "evidence_quote": str(meta.get("citation_plan_evidence_quote") or meta.get("local_evidence_excerpt") or hit.get("text") or "")[:900],
            "block_id": str(meta.get("block_id") or ""),
            "anchor_id": str(meta.get("anchor_id") or ""),
            "anchor_kind": str(meta.get("anchor_kind") or ""),
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
        })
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


@router.post(
    "/conversations/{conv_id}/local-evidence-turn",
    dependencies=[Depends(require_generation_rate_limit)],
)
def run_conversation_local_evidence_turn(conv_id: str, body: LocalEvidenceTurnBody):
    clean_prompt = str(body.prompt or "").replace("\x00", "").strip()
    if not clean_prompt:
        raise HTTPException(400, "prompt required")
    store = get_chat_store()
    conv = store.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(404, "conversation not found")

    is_first_turn = len(store.get_messages(conv_id, limit=1)) == 0
    source_lock_path = str(body.source_lock_path or "").strip()
    source_lock_name = str(body.source_lock_name or "").strip()
    if source_lock_path:
        source_lock_path = _resolve_allowed_paper_guide_source_path(source_lock_path)
    elif str(conv.get("mode") or "").strip().lower() == "paper_guide":
        bound_path = str(conv.get("bound_source_path") or "").strip()
        if bound_path:
            source_lock_path = bound_path
            source_lock_name = source_lock_name or str(conv.get("bound_source_name") or "").strip()

    user_msg_id = store.append_message(conv_id, "user", clean_prompt)
    local_settings = _settings_without_llm_keys(get_settings())
    payload = run_research_agent(
        clean_prompt,
        db_dir=local_settings.db_dir,
        settings=local_settings,
        top_k=max(1, min(20, int(body.top_k or 6))),
        temperature=0.0,
        max_tokens=1200,
        query_scope=str(body.query_scope or ""),
        selected_research_context=body.prompt_context or {},
        current_source_path=source_lock_path,
        current_source_name=source_lock_name,
        external_supplement_mode="disabled",
    )
    answer = str(payload.get("answer") or "").strip()
    raw_trace = payload.get("agent_trace") if isinstance(payload.get("agent_trace"), dict) else {}
    raw_hits = [h for h in list(payload.get("hits") or []) if isinstance(h, dict)]
    hits, citation_plan, canonical_paths = _build_local_evidence_system_a_plan(raw_hits)

    assistant_msg_id = store.append_message(conv_id, "assistant", answer)
    compact_trace = _gen_compact_agent_trace(raw_trace)
    source_summary = build_agent_source_summary(compact_trace) if compact_trace else {}
    meta_payload: dict[str, Any] = {
        "agent_trace": compact_trace,
        "agent_mode": "research_agent",
        "local_evidence_only": True,
        "answer_quality": {
            "minimum_ok": True,
            "has_hits": bool(hits),
            "citation_plan": citation_plan if hits else {},
        },
    }
    if canonical_paths:
        meta_payload["canonical_hit_paths"] = canonical_paths
    if source_summary:
        meta_payload["agent_source_summary"] = source_summary
    store.merge_message_meta(assistant_msg_id, meta_payload)

    if hits:
        prompt_sig = hashlib.sha1(clean_prompt.encode("utf-8", errors="ignore")).hexdigest()[:16]
        scores = [float(h.get("score") or 0.0) for h in hits]
        store.upsert_message_refs(
            user_msg_id=user_msg_id,
            conv_id=conv_id,
            prompt=clean_prompt,
            prompt_sig=prompt_sig,
            hits=hits,
            scores=scores,
            used_query=clean_prompt,
            used_translation=False,
        )

    if is_first_turn and _is_default_conversation_title(str(conv.get("title") or "")):
        auto_title = " ".join(clean_prompt.split())[:48]
        if auto_title:
            store.set_title(conv_id, auto_title)

    return {
        "conversation_id": conv_id,
        "user_message_id": int(user_msg_id),
        "assistant_message_id": int(assistant_msg_id),
        "answer": answer,
        "agent_trace": compact_trace,
        "agent_source_summary": source_summary,
        "hit_count": len(hits),
    }


@router.patch("/messages/{msg_id}")
def update_message(msg_id: int, body: UpdateMsgBody):
    ok = get_chat_store().update_message_content(msg_id, body.content, touch_conversation=True)
    if not ok:
        raise HTTPException(404, "message not found")
    return {"ok": True}


@router.delete("/messages/{msg_id}")
def delete_message(msg_id: int):
    store = get_chat_store()
    if not store.message_exists(msg_id):
        raise HTTPException(404, "message not found")
    auto_backup = _dangerous_auto_snapshot(
        "chat_message_delete",
        label=str(msg_id),
        metadata={"message_id": int(msg_id)},
    )
    ok = store.delete_message(msg_id)
    if not ok:
        raise HTTPException(404, "message not found")
    return {"ok": True, "auto_backup": auto_backup}


@router.get("/conversations/{conv_id}/refs")
def list_refs(conv_id: str):
    return get_chat_store().list_message_refs(conv_id)


@router.patch("/conversations/{conv_id}/title")
def update_title(conv_id: str, body: UpdateTitleBody):
    title = str(body.title or "").replace("\n", " ").strip()
    if not title:
        raise HTTPException(400, "title is required")
    ok = get_chat_store().set_title(conv_id, body.title)
    if not ok:
        raise HTTPException(404, "conversation not found")
    return {"ok": True}


@router.patch("/conversations/{conv_id}/project")
def update_conversation_project(conv_id: str, body: UpdateProjectBody):
    project_id = body.project_id
    if isinstance(project_id, str):
        project_id = project_id.strip() or None
    store = get_chat_store()
    if store.get_conversation(conv_id) is None:
        raise HTTPException(404, "conversation not found")
    if project_id and store.get_project(project_id) is None:
        raise HTTPException(404, "project not found")
    ok = store.set_conversation_project(conv_id, project_id)
    if not ok:
        raise HTTPException(404, "conversation not found")
    return {"ok": True}


@router.patch("/conversations/{conv_id}/guide")
def update_conversation_guide(conv_id: str, body: UpdateConversationGuideBody):
    store = get_chat_store()
    bound_source_path = body.bound_source_path
    if isinstance(bound_source_path, str) and bound_source_path.strip():
        bound_source_path = _resolve_allowed_paper_guide_source_path(bound_source_path)
    ok = store.set_conversation_guide(
        conv_id,
        mode=body.mode,
        bound_source_path=bound_source_path,
        bound_source_name=body.bound_source_name,
        bound_source_ready=body.bound_source_ready,
    )
    if not ok:
        raise HTTPException(404, "conversation not found")
    conv = store.get_conversation(conv_id) or {}
    _kickoff_paper_guide_prefetch_if_needed(
        mode=str(conv.get("mode") or ""),
        source_path=str(conv.get("bound_source_path") or ""),
        source_name=str(conv.get("bound_source_name") or ""),
        source_ready=_coerce_bool_flag(conv.get("bound_source_ready")),
    )
    return {"ok": True}
