"""Replay an existing turn without borrowing the next draft or a new guide binding."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from fastapi import HTTPException

from kb.retrieval_source_scope import basket_source

_PUBLIC_OPTIONS = ("top_k", "temperature", "max_tokens", "deep_read", "image_only", "paper_guide")
_META_FIELDS = ("prompt_context", "query_scope", "agent_mode_requested", "external_supplement_mode",
                "retrieval_mode", "reasoning_mode")


def _fingerprint(text: str, attachments: list, meta: dict, options: dict) -> str:
    saved = {k: meta.get(k) for k in _META_FIELDS}
    payload = json.dumps([text, attachments, saved, options], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_digest(resolved: str) -> str:
    """Use only canonical paths returned by the library's allow-list resolver."""
    digest = hashlib.sha256()
    with Path(resolved).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_digests(meta: dict, guide_path: str, resolve_source: Callable[[str], str],
                    expected: dict | None) -> dict[str, str]:
    # Hash each distinct source once before appending either message. Never guess
    # an identity for a title-only basket selection or a formerly missing file.
    sources: dict[str, str] = {}
    if guide_path:
        sources[guide_path] = "selected_paper_unavailable"
    for item in (meta.get("prompt_context") or {}).get("items", []):
        path = basket_source(item)
        if path and path in (item.get("sourcePath"), item.get("libraryMatchPath")):
            sources.setdefault(path, "selected_basket_unavailable")
        elif expected is not None and meta.get("query_scope") == "basket":
            raise HTTPException(409, "selected_basket_unavailable")
    digests: dict[str, str] = {}
    for source, error in sources.items():
        try:
            resolved = guide_path if source == guide_path else resolve_source(source)
            if not resolved:
                raise ValueError("missing source")
            if resolved not in digests:
                digests[resolved] = _source_digest(resolved)
        except (HTTPException, OSError, ValueError, RuntimeError) as exc:
            if expected is not None:
                raise HTTPException(409, error) from exc
            # Initial requests may still use a supplied excerpt. A retry must
            # never silently switch to a later file at the same position.
            digests[source] = ""
    if expected is not None and (digests != expected or not all(digests.values())):
        raise HTTPException(409, "generation_retry_source_changed")
    return digests


def remember_generation(meta: dict, body, text: str, attachments: list, *,
                        guide: bool, source_path: str, source_name: str, resolve_source: Callable[[str], str],
                        expected_digests: dict | None) -> None:
    # Never serialize model credentials, workspace settings, or a second copy of the excerpts.
    options = {
        "top_k": body.top_k, "temperature": body.temperature, "max_tokens": body.max_tokens,
        "deep_read": body.deep_read, "image_only": not body.prompt.strip(), "paper_guide": guide,
        "source_lock_path": source_path if guide else "", "source_lock_name": source_name if guide else "",
        "preferred_sources": body.preferred_sources,
        "source_digests": _source_digests(meta, source_path if guide else "", resolve_source, expected_digests),
    }
    meta["_generation_retry"] = {
        "version": 1, "options": options, "digest": _fingerprint(text, attachments, meta, options),
    }


def public_retry_meta(meta: dict) -> dict:
    if "_generation_retry" not in meta:
        return meta
    public = dict(meta)
    recipe = public.pop("_generation_retry")
    options = recipe.get("options") if isinstance(recipe, dict) else None
    if isinstance(options, dict) and recipe.get("version") == 1:
        public["generation_retry"] = {k: options.get(k) for k in _PUBLIC_OPTIONS}
    return public


def verify_retried_images(saved: list[dict], verified: list[dict]) -> None:
    """A file at the same path can have changed since the failed turn."""
    invalid = HTTPException(409, "generation_retry_image_unavailable")
    if len(verified) != len(saved):
        raise invalid
    for original, image in zip(saved, verified):
        if original.get("path") != image.get("path"):
            raise invalid
        digest = hashlib.sha1()
        try:
            with Path(image["path"]).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            raise invalid from exc
        if original.get("sha1") != digest.hexdigest():
            raise invalid


def restore_generation(store, request) -> tuple[dict, dict]:
    """Validate the same adjacent pair, including after a reload or deletion."""
    invalid = HTTPException(409, "generation_retry_unavailable")
    uid, aid = request.retry_user_msg_id, request.retry_assistant_msg_id
    if not uid or not aid or uid >= aid:
        raise invalid
    pair, *_ = store.get_messages_page(request.conv_id, limit=2, before_id=aid + 1)
    if (len(pair) != 2 or pair[0]["id"] != uid or pair[1]["id"] != aid
            or pair[0]["role"] != "user" or pair[1]["role"] != "assistant"):
        raise invalid
    original = pair[0]
    meta = original["meta"]
    recipe = meta.get("_generation_retry")
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise invalid
    options = recipe.get("options")
    text, attachments = original["content"], original["attachments"]
    if not isinstance(options, dict) or recipe.get("digest") != _fingerprint(text, attachments, meta, options):
        raise invalid
    if options["paper_guide"] and not options["source_lock_path"]:
        raise HTTPException(409, "selected_paper_unavailable")
    context = meta.get("prompt_context") or {}
    digests = options.get("source_digests")
    if not isinstance(digests, dict):
        raise invalid
    external = meta.get("external_supplement_mode", "disabled")
    if external != "disabled" and request.external_supplement_mode != external:
        raise invalid
    return {
        "conv_id": request.conv_id, "prompt": "" if options["image_only"] else text,
        "image_attachments": attachments, "prompt_context": context,
        "query_scope": meta.get("query_scope", ""), "agent_mode": bool(meta.get("agent_mode_requested")),
        "external_supplement_mode": external, "retrieval_mode": meta.get("retrieval_mode", "bm25"),
        "reasoning_mode": meta.get("reasoning_mode", "fast"),
        **{key: options[key] for key in ("source_lock_path", "source_lock_name", "preferred_sources",
                                         "top_k", "temperature", "max_tokens", "deep_read")},
    }, digests
