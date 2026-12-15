"""Non-destructive local PDF intake hints with persistent cache and fuzzy version matching.

Exact file identity stays SHA-1 based.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import fitz

from kb.pdf_page_access import get_pdf_text

_CACHE_FILE = ".kb_pdf_intake_signals.json"
_CACHE_VERSION = 2
_CACHE_LOCK = threading.RLock()
_ARXIV_NOTICE = re.compile(
    r"arxiv:\s*(\d{4}\.\d{4,5})v[1-9]\d*\s+\[[a-z.-]+\]\s+\d{1,2}\s+[a-z]{3}\s+\d{4}", re.I,
)
_LICENSE = re.compile(r"^(?:provided proper attribution|permission to (?:make|copy)|this (?:work|article) is licensed)", re.I)
_BANNER_LINE_RE = re.compile(
    r"^(?:research\s+article|review\s+article|original\s+article|article|letter|letters|perspective|"
    r"(?:(?:published|accepted|under review) as a conference paper|submitted to)\b.*|"
    r"(?:preprint[.,]?\s*)?(?:under review|not peer reviewed)\.?|"
    r"communications?|nature\s+\w+|optics\s+(?:express|letters)|light:\s*science\s*&\s*applications|"
    r"science\s+advances|ieee\s+transactions.*|arxiv:\S+|vol\.\s*\d+.*|www\.\S+|©.*|copyright.*)$",
    re.I,
)
_TITLE_STOP = {"the", "and", "for", "with", "from", "via", "using", "into", "under", "over", "based"}


class _Signals(NamedTuple):
    title: str = ""
    doi: str = ""
    digest: str = ""
    shingles: tuple[str, ...] = ()
    arxiv: str = ""


def _arxiv_margin(blocks: list[tuple], width: float) -> str:
    # A citation, file name or discussion in the body does not identify this PDF.
    for x0, y0, x1, y1, text, *_ in blocks:
        if x1 > width * 0.12 or y1 - y0 <= 2 * (x1 - x0):
            continue
        if match := _ARXIV_NOTICE.fullmatch(text.strip()):
            return match[1]
    return ""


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


def _paragraphs_match(digest_a: str, shingles_a: tuple[str, ...], digest_b: str, shingles_b: tuple[str, ...]) -> bool:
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
    if _LICENSE.match(block.strip()):
        return ""
    lines = [ln.strip() for ln in str(block or "").splitlines() if ln.strip()]
    kept = [ln for ln in lines if not _BANNER_LINE_RE.fullmatch(ln)]
    return " ".join(kept).strip()


@lru_cache(maxsize=2048)
def _signals(path: Path, mtime_ns: int, size: int, sha1: str = "", file_id: str = "") -> _Signals:
    with fitz.open(path) as pdf:
        first = pdf[0]
        text_blocks = [b for b in get_pdf_text(first, "blocks") if b[6] == 0]
        arxiv = _arxiv_margin(text_blocks, first.rect.width)
        blocks = [str(b[4]).strip() for b in text_blocks]
        front = "\n".join(blocks)
        body = re.split(r"\babstract\b|摘\s*要", front, maxsplit=1, flags=re.I)
        title = str((pdf.metadata or {}).get("title") or "").strip()
        if (len(_key(title)) < 12 or title.lower().startswith(("untitled", "microsoft word", "arxiv:"))
                or _BANNER_LINE_RE.fullmatch(title) or _LICENSE.match(title)):
            title = ""
            for raw_b in blocks[:8]:
                raw_b, *abstract = re.split(r"\babstract\b|摘\s*要", raw_b, maxsplit=1, flags=re.I)
                cleaned = _clean_candidate_block(raw_b)
                if 18 <= len(cleaned) <= 220 and not re.search(r"doi|arxiv:|@|https?://|\babstract\b|copyright", cleaned, re.I):
                    title = cleaned
                    break
                if abstract:
                    break
            if not title:
                for raw_ln in body[0].splitlines()[:12]:
                    ln = raw_ln.strip()
                    if not ln or _BANNER_LINE_RE.fullmatch(ln) or _LICENSE.match(ln):
                        continue
                    if 18 <= len(ln) <= 220 and not re.search(r"doi|arxiv:|@|https?://|copyright", ln, re.I):
                        title = ln
                        break
        paragraph = body[1] if len(body) > 1 else next((b for b in blocks if len(b) >= 160), "")
        normalized = _key(paragraph)[:140]
        fingerprint = hashlib.sha256(normalized.encode()).hexdigest() if len(normalized) >= 100 else ""
        shingle_list = tuple(_shingles(paragraph[:600]))
        found_doi = _doi(body[0][:1800])
        return _Signals(" ".join(title.split())[:280], found_doi, fingerprint, shingle_list, arxiv)


def _load_disk_cache(pdf_dir: Path) -> dict[str, dict]:
    try:
        data = json.loads((pdf_dir / _CACHE_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {key: row for key, row in data.items()
                    if isinstance(row, dict) and row.get("version") == _CACHE_VERSION}
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _save_disk_cache(pdf_dir: Path, cache: dict[str, dict]) -> None:
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=pdf_dir, prefix=_CACHE_FILE, suffix=".tmp",
                                         encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(cache, stream, ensure_ascii=False)
        tmp.replace(pdf_dir / _CACHE_FILE)
    except (OSError, ValueError, RecursionError):
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _cached_signals(entry: dict, identity: dict) -> _Signals | None:
    if any(entry.get(key) != value for key, value in identity.items()):
        return None
    title, doi, digest, arxiv = (entry.get(k) for k in ("title", "doi", "digest", "arxiv"))
    shingles = entry.get("shingles")
    if not all(isinstance(v, str) for v in (title, doi, digest, arxiv)):
        return None
    if len(title) > 280 or len(doi) > 512 or (doi and _doi(doi) != doi):
        return None
    if digest and not re.fullmatch(r"[0-9a-f]{64}", digest):
        return None
    if arxiv and not re.fullmatch(r"\d{4}\.\d{4,5}", arxiv):
        return None
    if not isinstance(shingles, list) or len(shingles) > 48:
        return None
    if any(not isinstance(s, str) or not re.fullmatch(r"[0-9a-f]{10}", s) for s in shingles):
        return None
    return _Signals(title, doi, digest, tuple(shingles), arxiv)


def _inspect(path: Path, *, sha1: str = "", key: str = "", cache: dict[str, dict] | None = None) -> tuple[_Signals, bool]:
    try:
        stat = path.stat()
    except OSError:
        return _Signals(), False
    sha1 = sha1.lower() if re.fullmatch(r"[a-fA-F0-9]{40}", sha1) else ""
    file_id = f"{stat.st_dev}:{stat.st_ino}:{stat.st_ctime_ns}"
    identity = {"version": _CACHE_VERSION, "sha1": sha1, "file_id": file_id,
                "mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    if cache is not None and key in cache:
        cached = _cached_signals(cache[key], identity)
        if cached is not None:
            return cached, False
    try:
        result = _signals(path, stat.st_mtime_ns, stat.st_size, sha1, file_id)
    except (OSError, RuntimeError, ValueError, IndexError, TypeError):
        removed = cache is not None and cache.pop(key, None) is not None
        return _Signals(), removed
    if cache is not None:
        cache[key] = {**identity, **result._asdict()}
    return result, cache is not None


def inspect_duplicates(
    upload: Path, pdf_dir: Path, records: list[dict], suggested: str = "", *, upload_sha1: str = "",
) -> dict:
    incoming, _ = _inspect(upload, sha1=upload_sha1)
    candidate_titles = [t for t in (incoming.title, suggested) if len(_key(t)) >= 18]
    matches = []
    root = pdf_dir.resolve()
    upload_path = upload.resolve()
    if candidate_titles or incoming.doi or incoming.digest or incoming.shingles or incoming.arxiv:
        with _CACHE_LOCK:
            disk_cache = _load_disk_cache(root)
            dirty = False
            seen: set[str] = set()
            for record in records:
                try:
                    path = Path(str(record.get("path") or "")).resolve()
                    relative = path.relative_to(root)
                    if path.suffix.lower() != ".pdf" or path == upload_path or not path.is_file():
                        continue
                except (ValueError, OSError, RuntimeError):
                    continue
                key = Path(os.path.normcase(relative)).as_posix()
                if key in seen:
                    continue
                seen.add(key)
                meta = record.get("citation_meta")
                meta = meta if isinstance(meta, dict) else {}
                other, updated = _inspect(path, sha1=str(record.get("sha1") or ""), key=key, cache=disk_cache)
                dirty = dirty or updated
                reasons = []
                if incoming.doi and incoming.doi in (other.doi, _doi(str(meta.get("doi") or ""))):
                    reasons.append("DOI")
                if incoming.arxiv and incoming.arxiv == other.arxiv:
                    reasons.append("arXiv")
                meta_title = str(meta.get("title") or "")
                if any(_titles_match(ct, ot) for ct in candidate_titles for ot in (other.title, meta_title) if ot):
                    reasons.append("title")
                if _paragraphs_match(incoming.digest, incoming.shingles, other.digest, other.shingles):
                    reasons.append("paragraph")
                if reasons:
                    matches.append({"name": path.name, "signals": reasons})
            if dirty:
                _save_disk_cache(root, disk_cache)
    matches.sort(key=lambda item: (bool({"DOI", "arXiv"} & set(item["signals"])), len(item["signals"])),
                 reverse=True)
    return {"local_title": incoming.title, "local_doi": incoming.doi, "possible_duplicates": matches[:3]}
