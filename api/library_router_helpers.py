from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any

from kb.file_ops import _path_exists, _path_is_dir, _to_os_path
from kb.pdf_tools import PdfMetaSuggestion

_QUALITY_DISK_CACHE_LOCK = threading.Lock()
_QUALITY_DISK_CACHE_LOADED = False
_QUALITY_DISK_CACHE_DIRTY = False
_QUALITY_DISK_CACHE_ENTRIES: dict[str, dict[str, Any]] = {}
_QUALITY_DISK_CACHE_MAX_ENTRIES = 600


def _quality_disk_cache_path() -> Path:
    override = str(os.environ.get("KB_QUALITY_CACHE_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    return Path(tempfile.gettempdir()) / "pi_zaya_conversion_quality_cache_v1.json"


def _ensure_quality_disk_cache_loaded_locked() -> None:
    global _QUALITY_DISK_CACHE_LOADED
    if _QUALITY_DISK_CACHE_LOADED:
        return
    _QUALITY_DISK_CACHE_LOADED = True
    cache_file = _quality_disk_cache_path()
    if not cache_file.is_file():
        return
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if isinstance(entries, dict):
            for k, v in entries.items():
                if isinstance(k, str) and isinstance(v, dict):
                    _QUALITY_DISK_CACHE_ENTRIES[k] = v
    except Exception:
        _QUALITY_DISK_CACHE_ENTRIES.clear()


def _load_disk_cached_quality_summary(
    cache_key: str,
    *,
    md_mtime_ns: int,
    md_size: int,
    report_mtime_ns: int,
    report_size: int,
    rules_version: int | str,
) -> dict[str, Any] | None:
    if not cache_key:
        return None
    sig = [int(md_mtime_ns), int(md_size), int(report_mtime_ns), int(report_size), str(rules_version)]
    with _QUALITY_DISK_CACHE_LOCK:
        _ensure_quality_disk_cache_loaded_locked()
        entry = _QUALITY_DISK_CACHE_ENTRIES.get(cache_key)
        if not isinstance(entry, dict):
            return None
        if entry.get("sig") != sig:
            return None
        payload = entry.get("payload")
        return dict(payload) if isinstance(payload, dict) else None


def _store_disk_cached_quality_summary(
    cache_key: str,
    *,
    md_mtime_ns: int,
    md_size: int,
    report_mtime_ns: int,
    report_size: int,
    rules_version: int | str,
    payload: dict[str, Any],
    flush: bool = False,
) -> None:
    global _QUALITY_DISK_CACHE_DIRTY
    if not cache_key or not isinstance(payload, dict):
        return
    sig = [int(md_mtime_ns), int(md_size), int(report_mtime_ns), int(report_size), str(rules_version)]
    with _QUALITY_DISK_CACHE_LOCK:
        _ensure_quality_disk_cache_loaded_locked()
        _QUALITY_DISK_CACHE_ENTRIES.pop(cache_key, None)
        _QUALITY_DISK_CACHE_ENTRIES[cache_key] = {
            "sig": sig,
            "payload": dict(payload),
        }
        while len(_QUALITY_DISK_CACHE_ENTRIES) > _QUALITY_DISK_CACHE_MAX_ENTRIES:
            oldest_key = next(iter(_QUALITY_DISK_CACHE_ENTRIES))
            _QUALITY_DISK_CACHE_ENTRIES.pop(oldest_key, None)
        _QUALITY_DISK_CACHE_DIRTY = True
    if flush:
        _flush_disk_cached_quality_summaries()


def _flush_disk_cached_quality_summaries() -> None:
    global _QUALITY_DISK_CACHE_DIRTY
    with _QUALITY_DISK_CACHE_LOCK:
        if not _QUALITY_DISK_CACHE_DIRTY:
            return
        snapshot = {"version": 1, "entries": dict(_QUALITY_DISK_CACHE_ENTRIES)}
        _QUALITY_DISK_CACHE_DIRTY = False
    cache_file = _quality_disk_cache_path()
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_file.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_file, cache_file)
    except Exception:
        pass


def _build_library_items_parallel(
    pdfs: list[Path],
    builder: Callable[[Path], dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(pdfs) < 6:
        items = [builder(pdf) for pdf in pdfs]
        _flush_disk_cached_quality_summaries()
        return items
    max_workers = min(4, len(pdfs))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        items = list(pool.map(builder, pdfs))
    _flush_disk_cached_quality_summaries()
    return items


def _suggestion_basis_meta(suggestion: PdfMetaSuggestion, *, venue: str, year: str, title: str) -> dict:
    match_method = str(getattr(suggestion, "match_method", "") or "").strip()
    year_source = str(getattr(suggestion, "year_source", "") or "").strip()
    if match_method == "doi":
        basis_label = "DOI确认"
        basis_detail = "题录由 DOI 直连确认。"
    elif match_method == "crossref_strong":
        basis_label = "Crossref强匹配"
        basis_detail = "题录由 Crossref 强匹配确认。"
    elif match_method == "crossref_weak" and year_source == "filename" and year:
        basis_label = "年份沿用文件名"
        basis_detail = "Crossref 未形成强确认，年份沿用原文件名。"
    elif match_method == "crossref_weak":
        basis_label = "Crossref弱匹配"
        basis_detail = "Crossref 未形成强确认，年份未直接采用。"
    elif year_source == "filename" and year:
        basis_label = "年份沿用文件名"
        basis_detail = "年份沿用原文件名，未额外做强校验。"
    elif year_source == "heuristic" and year:
        basis_label = "首页文本提取"
        basis_detail = "年份根据 PDF 首页文本规则提取。"
    elif year_source == "llm" and year:
        basis_label = "LLM提取"
        basis_detail = "年份根据首页内容由 LLM 抽取。"
    else:
        basis_label = "启发式建议"
        basis_detail = "建议名来自标题/会议信息提取，未形成强确认。"
    return {
        "venue": str(venue or ""),
        "year": str(year or ""),
        "title": str(title or ""),
        "match_method": match_method,
        "year_source": year_source,
        "basis_label": basis_label,
        "basis_detail": basis_detail,
    }


def _strip_known_source_ext(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return ""
    s = re.sub(r"\.en\.md$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.md$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.pdf$", "", s, flags=re.IGNORECASE)
    return s.strip()


def _safe_delete_file(path_obj: Path) -> tuple[bool, str]:
    p = Path(path_obj)
    try:
        if not _path_exists(p):
            return True, "not found"
    except Exception:
        pass
    err = ""
    try:
        os.remove(_to_os_path(p))
    except Exception as exc:
        err = str(exc)
        try:
            p.unlink()
            err = ""
        except Exception as exc2:
            err = str(exc2) or err
    try:
        if _path_exists(p):
            return False, err or "still exists after delete"
    except Exception:
        pass
    return True, ""


def _safe_delete_tree(path_obj: Path) -> tuple[bool, str]:
    p = Path(path_obj)
    try:
        if not _path_exists(p):
            return True, "not found"
        if not _path_is_dir(p):
            return False, "target is not a directory"
    except Exception:
        pass
    err = ""
    try:
        shutil.rmtree(_to_os_path(p), ignore_errors=False)
    except Exception as exc:
        err = str(exc)
        try:
            shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass
    try:
        if _path_exists(p):
            return False, err or "directory still exists after delete"
    except Exception:
        pass
    return True, ""


def _normalized_path_key(raw: str | Path) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    try:
        return str(Path(s).expanduser().resolve())
    except Exception:
        return s


def _normalized_path_compare_key(raw: str | Path) -> str:
    key = _normalized_path_key(raw)
    if not key:
        return ""
    key = key.replace("\\", "/")
    return key.casefold() if os.name == "nt" else key


def _reference_index_path_key(raw: str | Path) -> str:
    key = _normalized_path_key(raw)
    return key.strip().lower() if key else ""


def _task_repair_run_ids(info: dict | None) -> list[str]:
    if not isinstance(info, dict):
        return []
    values: list[object] = []
    raw_ids = info.get("repair_run_ids")
    if isinstance(raw_ids, list):
        values.extend(raw_ids)
    values.append(info.get("repair_run_id"))
    repair_context = info.get("repair_context") if isinstance(info.get("repair_context"), dict) else {}
    values.append(repair_context.get("repair_run_id"))
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        text = str(raw or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _merge_task_map_entry(mapping: dict[str, dict], key: str, info: dict) -> None:
    k = str(key or "").strip()
    if not k:
        return
    prev = mapping.get(k)
    if not isinstance(prev, dict):
        mapping[k] = dict(info)
        return
    merged = dict(prev)
    merged["queued"] = bool(prev.get("queued")) or bool(info.get("queued"))
    merged["running"] = bool(prev.get("running")) or bool(info.get("running"))
    merged["replace"] = bool(prev.get("replace")) or bool(info.get("replace"))
    prev_q = int(prev.get("queue_pos") or 0)
    next_q = int(info.get("queue_pos") or 0)
    if next_q > 0 and ((prev_q <= 0) or (next_q < prev_q)):
        merged["queue_pos"] = next_q
    else:
        merged["queue_pos"] = prev_q
    next_tid = str(info.get("task_id") or "").strip()
    if next_tid and (not str(prev.get("task_id") or "").strip()):
        merged["task_id"] = next_tid
    repair_run_ids = _task_repair_run_ids(prev) + _task_repair_run_ids(info)
    if repair_run_ids:
        seen_repair_run_ids: set[str] = set()
        merged_repair_run_ids: list[str] = []
        for repair_run_id in repair_run_ids:
            if repair_run_id in seen_repair_run_ids:
                continue
            seen_repair_run_ids.add(repair_run_id)
            merged_repair_run_ids.append(repair_run_id)
        merged["repair_run_ids"] = merged_repair_run_ids[:20]
        if not str(merged.get("repair_run_id") or "").strip():
            merged["repair_run_id"] = merged_repair_run_ids[0]
    if (not isinstance(merged.get("repair_context"), dict)) and isinstance(info.get("repair_context"), dict):
        merged["repair_context"] = dict(info.get("repair_context") or {})
    for field in (
        "cur_page_done",
        "cur_page_total",
        "cur_page_msg",
        "running_pages",
        "running_page_count",
        "conversion_stage",
    ):
        if field in info:
            merged[field] = info.get(field)
    mapping[k] = merged
