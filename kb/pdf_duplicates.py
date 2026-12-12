"""Non-destructive local PDF intake hints. Exact file identity stays SHA-1 based."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import fitz


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _doi(text: str) -> str:
    match = re.search(r"\b10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+", text, re.I)
    return match[0].casefold().rstrip(".,;)") if match else ""


@lru_cache(maxsize=2048)
def _signals(path: Path, mtime_ns: int, size: int) -> tuple[str, str, str]:
    with fitz.open(path) as pdf:
        blocks = [str(b[4]).strip() for b in pdf[0].get_text("blocks") if b[6] == 0]
        title = str((pdf.metadata or {}).get("title") or "").strip()
        if len(_key(title)) < 12 or title.lower().startswith(("untitled", "microsoft word", "arxiv:")):
            title = next((b for b in blocks[:6] if 18 <= len(b) <= 200 and not re.search(r"doi|arxiv:|@|https?://|abstract|copyright", b, re.I)), "")
        front = "\n".join(blocks)
        body = re.split(r"\babstract\b|摘\s*要", front, maxsplit=1, flags=re.I)
        paragraph = body[1] if len(body) > 1 else next((b for b in blocks if len(b) >= 160), "")
        normalized = _key(paragraph)[:140]
        fingerprint = hashlib.sha256(normalized.encode()).hexdigest() if len(normalized) >= 100 else ""
        return " ".join(title.split())[:280], _doi(body[0][:1500]), fingerprint


def _inspect(path: Path) -> tuple[str, str, str]:
    try:
        stat = path.stat()
        return _signals(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, RuntimeError, ValueError, IndexError, TypeError):
        return "", "", ""


def inspect_duplicates(upload: Path, pdf_dir: Path, records: list[dict], suggested: str = "") -> dict:
    title, doi, digest = _inspect(upload)
    titles = {_key(t) for t in (title, suggested) if len(_key(t)) >= 18}
    matches = []
    root = pdf_dir.resolve()
    if titles or doi or digest:
        for record in records:
            path = Path(str(record.get("path") or ""))
            if path.suffix.lower() != ".pdf" or not path.is_file() or not path.resolve().is_relative_to(root):
                continue
            meta = record.get("citation_meta") or {}
            other_title, other_doi, other_digest = _inspect(path)
            reasons = []
            if doi and doi in (other_doi, _doi(str(meta.get("doi") or ""))):
                reasons.append("DOI")
            if titles.intersection({_key(other_title), _key(str(meta.get("title") or ""))}):
                reasons.append("title")
            if digest and digest == other_digest:
                reasons.append("paragraph")
            if reasons:
                matches.append({"name": path.name, "signals": reasons})
    matches.sort(key=lambda item: ("DOI" in item["signals"], len(item["signals"])), reverse=True)
    return {"local_title": title, "local_doi": doi, "possible_duplicates": matches[:3]}
