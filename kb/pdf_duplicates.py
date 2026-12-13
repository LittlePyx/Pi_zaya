"""Non-destructive local PDF intake hints with persistent cache and fuzzy version matching.

Exact file identity stays SHA-1 based.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from functools import lru_cache
from pathlib import Path

import fitz

_CACHE_FILE = ".kb_pdf_intake_signals.json"
_CACHE_LOCK = threading.RLock()
_BANNER_LINE_RE = re.compile(
    r"^(?:research\s+article|review\s+article|original\s+article|article|letter|letters|perspective|"
    r"communications?|nature\s+\w+|optics\s+(?:express|letters)|light:\s*science\s*&\s*applications|"
    r"science\s+advances|ieee\s+transactions.*|arxiv:\S+|vol\.\s*\d+.*|www\.\S+|©.*|copyright.*)$",
    re.I,
)
_TITLE_STOP = {"the", "and", "for", "with", "from", "via", "using", "into", "under", "over", "based"}


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _title_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", str(text or "").casefold())
    tokens: set[str] = set()
    for w in words:
        if w in _TITLE_STOP:
            continue
        if w.isascii() and len(w) >= 5 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        tokens.add(w)
    return tokens


def _titles_match(left: str, right: str) -> bool:
    k1, k2 = _key(left), _key(right)
    if len(k1) >= 18 and k1 == k2:
        return True
    t1, t2 = _title_tokens(left), _title_tokens(right)
    if len(t1) < 3 or len(t2) < 3:
        return False
    inter = len(t1 & t2)
    union = len(t1 | t2)
    return inter >= 3 and (inter / max(1, union)) >= 0.75


def _shingles(text: str, width: int = 4, limit: int = 48) -> list[str]:
    words = re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]", str(text or "").casefold())
    if len(words) < width + 2:
        return []
    seen: list[str] = []
    for idx in range(0, min(len(words) - width + 1, 80)):
        gram = " ".join(words[idx:idx + width])
        h = hashlib.sha1(gram.encode("utf-8")).hexdigest()[:10]
        if h not in seen:
            seen.append(h)
            if len(seen) >= limit:
                break
    return seen


def _paragraphs_match(digest_a: str, shingles_a: list[str], digest_b: str, shingles_b: list[str]) -> bool:
    if digest_a and digest_a == digest_b:
        return True
    if len(shingles_a) < 5 or len(shingles_b) < 5:
        return False
    sa, sb = set(shingles_a), set(shingles_b)
    inter = len(sa & sb)
    return inter >= 5 and (inter / max(1, min(len(sa), len(sb)))) >= 0.55


def _doi(text: str) -> str:
    match = re.search(r"\b10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+", text, re.I)
    return match[0].casefold().rstrip(".,;)") if match else ""


def _clean_candidate_block(block: str) -> str:
    lines = [ln.strip() for ln in str(block or "").splitlines() if ln.strip()]
    kept = [ln for ln in lines if not _BANNER_LINE_RE.fullmatch(ln)]
    return " ".join(kept).strip()


@lru_cache(maxsize=2048)
def _signals(path: Path, mtime_ns: int, size: int) -> tuple[str, str, str, tuple[str, ...]]:
    with fitz.open(path) as pdf:
        blocks = [str(b[4]).strip() for b in pdf[0].get_text("blocks") if b[6] == 0]
        front = "\n".join(blocks)
        body = re.split(r"\babstract\b|摘\s*要", front, maxsplit=1, flags=re.I)
        title = str((pdf.metadata or {}).get("title") or "").strip()
        if len(_key(title)) < 12 or title.lower().startswith(("untitled", "microsoft word", "arxiv:")):
            title = ""
            for raw_b in blocks[:8]:
                cleaned = _clean_candidate_block(raw_b)
                if 18 <= len(cleaned) <= 220 and not re.search(r"doi|arxiv:|@|https?://|\babstract\b|copyright", cleaned, re.I):
                    title = cleaned
                    break
            if not title:
                for raw_ln in body[0].splitlines()[:12]:
                    ln = raw_ln.strip()
                    if not ln or _BANNER_LINE_RE.fullmatch(ln):
                        continue
                    if 18 <= len(ln) <= 220 and not re.search(r"doi|arxiv:|@|https?://|copyright", ln, re.I):
                        title = ln
                        break
        paragraph = body[1] if len(body) > 1 else next((b for b in blocks if len(b) >= 160), "")
        normalized = _key(paragraph)[:140]
        fingerprint = hashlib.sha256(normalized.encode()).hexdigest() if len(normalized) >= 100 else ""
        shingle_list = tuple(_shingles(paragraph[:600]))
        found_doi = _doi(body[0][:1800]) or _doi(front[:2400])
        return " ".join(title.split())[:280], found_doi, fingerprint, shingle_list


def _load_disk_cache(pdf_dir: Path) -> dict[str, dict]:
    cache_path = pdf_dir / _CACHE_FILE
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_disk_cache(pdf_dir: Path, cache: dict[str, dict]) -> None:
    cache_path = pdf_dir / _CACHE_FILE
    try:
        tmp = pdf_dir / f"{_CACHE_FILE}.tmp"
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass


def _inspect(path: Path, disk_cache: dict[str, dict] | None = None) -> tuple[tuple[str, str, str, tuple[str, ...]], bool]:
    try:
        stat = path.stat()
    except OSError:
        return ("", "", "", ()), False
    key = path.name
    if disk_cache is not None:
        entry = disk_cache.get(key)
        if (
            isinstance(entry, dict)
            and entry.get("mtime_ns") == stat.st_mtime_ns
            and entry.get("size") == stat.st_size
        ):
            return (
                str(entry.get("title") or ""),
                str(entry.get("doi") or ""),
                str(entry.get("digest") or ""),
                tuple(entry.get("shingles") or ()),
            ), False
    try:
        res = _signals(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, RuntimeError, ValueError, IndexError, TypeError):
        return ("", "", "", ()), False
    if disk_cache is not None:
        disk_cache[key] = {
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "title": res[0],
            "doi": res[1],
            "digest": res[2],
            "shingles": list(res[3]),
        }
    return res, disk_cache is not None


def inspect_duplicates(upload: Path, pdf_dir: Path, records: list[dict], suggested: str = "") -> dict:
    (title, doi, digest, shingles), _ = _inspect(upload, None)
    candidate_titles = [t for t in (title, suggested) if len(_key(t)) >= 18]
    matches = []
    root = pdf_dir.resolve()
    if candidate_titles or doi or digest or shingles:
        with _CACHE_LOCK:
            disk_cache = _load_disk_cache(root)
            dirty = False
            for record in records:
                path = Path(str(record.get("path") or ""))
                if path.suffix.lower() != ".pdf" or not path.is_file() or not path.resolve().is_relative_to(root):
                    continue
                if path.resolve() == upload.resolve():
                    continue
                meta = record.get("citation_meta") or {}
                (other_title, other_doi, other_digest, other_shingles), updated = _inspect(path, disk_cache)
                dirty = dirty or updated
                reasons = []
                if doi and doi in (other_doi, _doi(str(meta.get("doi") or ""))):
                    reasons.append("DOI")
                meta_title = str(meta.get("title") or "")
                if any(_titles_match(ct, ot) for ct in candidate_titles for ot in (other_title, meta_title) if ot):
                    reasons.append("title")
                if _paragraphs_match(digest, list(shingles), other_digest, list(other_shingles)):
                    reasons.append("paragraph")
                if reasons:
                    matches.append({"name": path.name, "signals": reasons})
            if dirty:
                _save_disk_cache(root, disk_cache)
    matches.sort(key=lambda item: ("DOI" in item["signals"], len(item["signals"])), reverse=True)
    return {"local_title": title, "local_doi": doi, "possible_duplicates": matches[:3]}
