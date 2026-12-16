from __future__ import annotations

import hashlib
import json
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunking import CHUNK_SCHEMA_VERSION

_PATH_META_KEYS = {
    "path",
    "source_path",
    "pdf_path",
    "md_path",
    "markdown_path",
    "asset_path",
}

_DOC_HASH_CACHE_LOCK = threading.Lock()
_DOC_HASH_CACHE: dict[tuple[str, int, int], list[tuple[str, str, str]]] = {}


@dataclass(frozen=True)
class DocumentSpec:
    token: str
    positions: tuple[int, ...]
    signature: str
    embedding_signature: str


@dataclass(frozen=True)
class CorpusSnapshot:
    chunks: list[dict]
    committed_docs_sha256: str
    corpus_fingerprint: str
    chunk_records: list[dict[str, str]]
    documents: tuple[DocumentSpec, ...]


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def path_independent_meta(value: object) -> object:
    if isinstance(value, dict):
        return {
            str(key): path_independent_meta(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(key).lower() not in _PATH_META_KEYS
            and not str(key).lower().endswith("_path")
        }
    if isinstance(value, (list, tuple)):
        return [path_independent_meta(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _chunk_record_triple(chunk: dict) -> tuple[str, str, str]:
    chunk_id = str(chunk.get("id") or "").strip()
    text_sha256 = sha256_bytes(str(chunk.get("text") or "").encode("utf-8"))
    meta = chunk.get("meta") if isinstance(chunk.get("meta"), dict) else {}
    metadata_sha256 = sha256_bytes(canonical_json_bytes(path_independent_meta(meta)))
    return chunk_id, text_sha256, metadata_sha256


def build_corpus_snapshot(
    db_dir: Path,
    *,
    load_chunks_fn: Callable[[Path], list[dict]],
    use_file_stat_cache: bool,
    error_cls: type[RuntimeError],
) -> CorpusSnapshot:
    docs_path = db_dir / "docs.json"
    docs_bytes = docs_path.read_bytes() if docs_path.exists() else b""
    raw_chunks = load_chunks_fn(db_dir)
    chunks: list[dict] = []

    # Pre-load per-document file signatures so unchanged document chunk hashes are reused O(1)
    doc_file_sigs: dict[str, tuple[str, int, int]] = {}
    if use_file_stat_cache:
        chunks_dir = db_dir / "chunks"
        if chunks_dir.is_dir():
            for jf in chunks_dir.glob("*.jsonl"):
                try:
                    st = jf.stat()
                    doc_file_sigs[jf.stem] = (str(jf.resolve(strict=False)), int(st.st_mtime_ns), int(st.st_size))
                except OSError:
                    continue

    chunks_by_doc: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    seen_chunk_ids: set[str] = set()
    grouped_positions: dict[str, list[int]] = defaultdict(list)

    for position, chunk in enumerate(raw_chunks):
        if not isinstance(chunk, dict):
            raise error_cls("invalid_chunk", f"chunk at position {position} is not an object")  # type: ignore[call-arg]
        chunk_id = str(chunk.get("id") or "").strip()
        if not chunk_id:
            raise error_cls("invalid_chunk", f"chunk at position {position} has no stable id")  # type: ignore[call-arg]
        if ":" not in chunk_id:
            raise error_cls(
                "invalid_chunk",
                f"chunk id {chunk_id!r} does not contain a document prefix",
            )  # type: ignore[call-arg]
        if chunk_id in seen_chunk_ids:
            raise error_cls("duplicate_chunk_id", f"duplicate chunk id: {chunk_id}")  # type: ignore[call-arg]
        seen_chunk_ids.add(chunk_id)
        # Validate IDs for the entire manifest, but never embed a generated
        # navigation hint. The caller's original BM25 rows remain in place.
        if isinstance(meta := chunk.get("meta"), dict) and "printed_equation_tag" in meta:
            continue
        offset = len(chunks)
        chunks.append(chunk)
        document_id = chunk_id.split(":", 1)[0]
        grouped_positions[document_id].append(offset)
        chunks_by_doc[document_id].append((offset, chunk))

    chunk_records: list[dict[str, str]] = [{} for _ in range(len(chunks))]
    for doc_id, indexed_doc_chunks in chunks_by_doc.items():
        sig_key = doc_file_sigs.get(doc_id)
        cached_triples: list[tuple[str, str, str]] | None = None
        if sig_key is not None:
            with _DOC_HASH_CACHE_LOCK:
                cand = _DOC_HASH_CACHE.get(sig_key)
                if cand is not None and len(cand) == len(indexed_doc_chunks):
                    if all(cand[i][0] == str(indexed_doc_chunks[i][1].get("id") or "").strip() for i in range(len(cand))):
                        cached_triples = cand
        if cached_triples is None:
            computed = [_chunk_record_triple(ch) for _pos, ch in indexed_doc_chunks]
            if sig_key is not None:
                with _DOC_HASH_CACHE_LOCK:
                    if len(_DOC_HASH_CACHE) > 2048:
                        _DOC_HASH_CACHE.clear()
                    _DOC_HASH_CACHE[sig_key] = computed
            cached_triples = computed
        for (pos, _ch), (cid, t_sha, m_sha) in zip(indexed_doc_chunks, cached_triples):
            chunk_records[pos] = {
                "chunk_id": cid,
                "text_sha256": t_sha,
                "metadata_sha256": m_sha,
            }

    pending_documents: list[tuple[str, tuple[int, ...], str, str]] = []
    for source_document_id, raw_positions in grouped_positions.items():
        positions = tuple(raw_positions)
        text_hashes = [chunk_records[position]["text_sha256"] for position in positions]
        content_rows = [
            {
                "text_sha256": chunk_records[position]["text_sha256"],
                "metadata_sha256": chunk_records[position]["metadata_sha256"],
            }
            for position in positions
        ]
        embedding_signature = sha256_bytes(canonical_json_bytes(text_hashes))
        signature = sha256_bytes(canonical_json_bytes(content_rows))
        pending_documents.append((source_document_id, positions, signature, embedding_signature))

    occurrences: dict[str, int] = defaultdict(int)
    documents: list[DocumentSpec] = []
    for _source_id, positions, signature, embedding_signature in sorted(
        pending_documents,
        key=lambda item: (item[2], item[3], item[0]),
    ):
        occurrence = occurrences[signature]
        occurrences[signature] += 1
        documents.append(
            DocumentSpec(
                token=f"{signature[:20]}-{occurrence}",
                positions=positions,
                signature=signature,
                embedding_signature=embedding_signature,
            )
        )

    corpus_fingerprint = sha256_bytes(
        canonical_json_bytes(
            {
                "chunk_schema_version": CHUNK_SCHEMA_VERSION,
                "document_signatures": sorted(document.signature for document in documents),
            }
        )
    )
    return CorpusSnapshot(
        chunks=chunks,
        committed_docs_sha256=sha256_bytes(docs_bytes),
        corpus_fingerprint=corpus_fingerprint,
        chunk_records=chunk_records,
        documents=tuple(documents),
    )
