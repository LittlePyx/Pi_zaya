from __future__ import annotations

import copy
import json
import re
import threading
from pathlib import Path
from typing import Any

from kb.citation_meta import _clean_doi, normalize_title_for_match, title_similarity
from kb.file_ops import _list_pdf_paths_fast, _resolve_md_output_paths
from kb.library_metadata_audit import infer_local_citation_suggestions
from kb.library_store import LibraryStore
from kb.reference_index import INDEX_FILE_NAME

_GRAPH_LOCK = threading.Lock()
_GRAPH_CACHE: tuple[tuple[Any, ...], dict[str, Any]] | None = None

_PAGE_MARKER_RE = re.compile(r"<!--\s*kb_page:\s*(\d+)\s*-->", re.IGNORECASE)
_HEADING_LINE_RE = re.compile(r"^\s*(#{1,4})\s+(.+?)\s*$")
_REFERENCES_HEADING_RE = re.compile(
    r"^\s*#{1,4}\s*(?:references|bibliography|literature\s+cited|参考文献)\b",
    re.IGNORECASE,
)
_BRACKET_GROUP_RE = re.compile(r"\[(\d{1,3}(?:\s*[,，\-–—]\s*\d{1,3})*)\]")


def _stat_sig(path: Path | None) -> tuple[int, int]:
    if path is None:
        return (0, 0)
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _parse_year_int(raw: Any) -> int | None:
    m = re.search(r"\b(19\d{2}|20\d{2})\b", str(raw or ""))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _clean_doi_key(raw: Any) -> str:
    s = str(raw or "").strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    return _clean_doi(s).lower()


def _bracket_group_contains_ref(group_inner: str, target_num: int) -> bool:
    for part in re.split(r"[,，]", group_inner):
        token = part.strip()
        if not token:
            continue
        range_match = re.match(r"^(\d{1,3})\s*[\-–—]\s*(\d{1,3})$", token)
        if range_match:
            lo = int(range_match.group(1))
            hi = int(range_match.group(2))
            if lo <= target_num <= hi:
                return True
        elif token.isdigit() and int(token) == target_num:
            return True
    return False


def _extract_first_citing_context(md_path: Path | None, ref_num: int) -> dict[str, Any]:
    if md_path is None or not md_path.is_file() or ref_num <= 0:
        return {"citing_page": 0, "citing_heading": "", "citing_snippet": ""}
    try:
        md_text = md_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return {"citing_page": 0, "citing_heading": "", "citing_snippet": ""}

    current_page = 1
    current_heading = ""
    prev_text_line = ""
    for raw_line in md_text.splitlines():
        pm = _PAGE_MARKER_RE.search(raw_line)
        if pm:
            try:
                current_page = max(1, int(pm.group(1)))
            except ValueError:
                pass
        if _REFERENCES_HEADING_RE.match(raw_line):
            break
        hm = _HEADING_LINE_RE.match(raw_line)
        if hm:
            heading_txt = re.sub(r"[*_`]|<!--[^>]*-->", "", hm.group(2)).strip()
            if heading_txt:
                current_heading = heading_txt
            prev_text_line = ""
            continue

        clean_line = re.sub(r"<!--[^>]*-->", " ", raw_line).strip()
        if not clean_line:
            continue
        if "[" not in clean_line:
            if len(clean_line) >= 12 and not clean_line.startswith("| ---"):
                prev_text_line = clean_line
            continue

        matched_here = False
        for gm in _BRACKET_GROUP_RE.finditer(clean_line):
            if _bracket_group_contains_ref(gm.group(1), ref_num):
                matched_here = True
                break
        if not matched_here:
            if len(clean_line) >= 12:
                prev_text_line = clean_line
            continue

        sentences = re.split(r"(?<=[.!?。！？])\s+", clean_line)
        chosen = clean_line
        for sent in sentences:
            if any(_bracket_group_contains_ref(m.group(1), ref_num) for m in _BRACKET_GROUP_RE.finditer(sent)):
                chosen = sent.strip()
                break
        chosen = re.sub(r"\s+", " ", chosen).strip(" |")
        if len(re.sub(r"\[\d+(?:[,，\-–—\s]*\d+)*\]", "", chosen).strip()) < 10 and prev_text_line:
            chosen = f"{prev_text_line.strip(' |')} {chosen}".strip()
        if len(chosen) > 280:
            chosen = chosen[:277].rstrip() + "..."
        return {
            "citing_page": current_page,
            "citing_heading": current_heading,
            "citing_snippet": chosen,
        }

    return {"citing_page": 0, "citing_heading": "", "citing_snippet": ""}


def _stem_key(name_or_path: str) -> str:
    name = Path(str(name_or_path or "").replace("\\", "/")).name
    low = name.lower()
    for suffix in (".en.md", ".zh.md", ".md", ".pdf"):
        if low.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.strip().casefold()


def build_in_library_citation_graph(
    *,
    lib_store: LibraryStore,
    db_dir: Path,
    pdf_dir: Path,
    md_dir: Path,
) -> dict[str, Any]:
    ref_index_path = Path(db_dir) / INDEX_FILE_NAME
    lib_db_path = getattr(lib_store, "db_path", None) or getattr(lib_store, "_db_path", None)
    sig = (
        _stat_sig(Path(lib_db_path) if lib_db_path else None),
        _stat_sig(ref_index_path),
        str(Path(pdf_dir).resolve(strict=False)).casefold(),
        str(Path(md_dir).resolve(strict=False)).casefold(),
    )
    global _GRAPH_CACHE
    with _GRAPH_LOCK:
        if _GRAPH_CACHE is not None and _GRAPH_CACHE[0] == sig:
            return copy.deepcopy(_GRAPH_CACHE[1])

    pdf_paths = sorted(_list_pdf_paths_fast(pdf_dir), key=lambda p: p.name.casefold())
    records_by_key: dict[str, dict[str, Any]] = {}
    for rec in lib_store.list_citation_records(limit=10000):
        raw_p = str(rec.get("path") or "").strip()
        if not raw_p:
            continue
        p = Path(raw_p)
        records_by_key[str(p.resolve(strict=False)).casefold()] = rec
        records_by_key[p.name.casefold()] = rec

    nodes_by_stem: dict[str, dict[str, Any]] = {}
    md_by_stem: dict[str, Path | None] = {}

    for pdf_path in pdf_paths:
        rec = (
            records_by_key.get(str(pdf_path.resolve(strict=False)).casefold())
            or records_by_key.get(pdf_path.name.casefold())
            or {}
        )
        meta = rec.get("citation_meta") if isinstance(rec.get("citation_meta"), dict) else {}
        _, md_main, md_exists = _resolve_md_output_paths(md_dir, pdf_path)
        local_sug = infer_local_citation_suggestions(
            pdf_path=pdf_path,
            md_path=md_main if md_exists else None,
            existing_meta=meta,
        )
        title = str(meta.get("title") or local_sug.get("title") or pdf_path.stem).strip()
        venue = str(meta.get("venue") or local_sug.get("venue") or "").strip()
        year_str = str(meta.get("year") or local_sug.get("year") or "").strip()
        doi = _clean_doi_key(meta.get("doi") or local_sug.get("doi") or "")
        display_name = str(meta.get("_kb_display_full_name") or pdf_path.name).strip() or pdf_path.name
        s_key = _stem_key(pdf_path.name)
        md_by_stem[s_key] = md_main if md_exists else None
        nodes_by_stem[s_key] = {
            "id": pdf_path.name,
            "pdf_name": pdf_path.name,
            "display_name": display_name,
            "title": title,
            "venue": venue,
            "year": year_str,
            "year_int": _parse_year_int(year_str) or _parse_year_int(display_name),
            "doi": doi,
            "md_exists": md_exists,
            "in_degree": 0,
            "out_degree": 0,
        }

    ref_docs: dict[str, Any] = {}
    if ref_index_path.is_file():
        try:
            payload = json.loads(ref_index_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("docs"), dict):
                ref_docs = payload["docs"]
        except Exception:
            ref_docs = {}

    doi_to_stem: dict[str, str] = {}
    for s_key, node in nodes_by_stem.items():
        if node["doi"]:
            doi_to_stem[node["doi"]] = s_key

    edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for doc_key, doc_obj in ref_docs.items():
        if not isinstance(doc_obj, dict):
            continue
        doc_path_str = str(doc_obj.get("path") or doc_obj.get("name") or doc_key)
        citing_stem = _stem_key(doc_path_str)
        citing_node = nodes_by_stem.get(citing_stem)
        if citing_node is None:
            continue
        citing_year = citing_node.get("year_int")
        refs_map = doc_obj.get("refs") if isinstance(doc_obj.get("refs"), dict) else {}

        for ref_key, ref_entry in refs_map.items():
            if not isinstance(ref_entry, dict):
                continue
            try:
                ref_num = int(ref_entry.get("num") or ref_key or 0)
            except ValueError:
                ref_num = 0
            ref_doi = _clean_doi_key(ref_entry.get("doi") or "")
            ref_title = str(ref_entry.get("title") or "").strip(" “”\"'")
            ref_raw = str(ref_entry.get("raw") or "")
            ref_year = _parse_year_int(ref_entry.get("year")) or _parse_year_int(ref_raw)

            matched_stem = ""
            match_method = ""

            if ref_doi and ref_doi in doi_to_stem:
                cand_stem = doi_to_stem[ref_doi]
                if cand_stem != citing_stem:
                    cand_node = nodes_by_stem[cand_stem]
                    cand_year = cand_node.get("year_int")
                    year_ok = not (
                        (citing_year and cand_year and cand_year > citing_year + 1)
                        or (ref_year and cand_year and abs(ref_year - cand_year) > 1)
                    )
                    # Guard against polluted Crossref DOIs stored on an unrelated reference:
                    # unless the DOI string literally appears in the raw bibliography entry,
                    # require reasonable title/text similarity with the candidate paper.
                    doi_in_raw = ref_doi in ref_raw.lower()
                    title_check_basis = ref_title or ref_raw
                    title_ok = doi_in_raw or (
                        bool(title_check_basis)
                        and max(
                            title_similarity(ref_title, cand_node["title"]) if ref_title else 0.0,
                            title_similarity(ref_raw, cand_node["title"]) if ref_raw else 0.0,
                        )
                        >= 0.45
                    )
                    if year_ok and title_ok:
                        matched_stem = cand_stem
                        match_method = "doi"

            if not matched_stem and (ref_title or ref_raw):
                best_sim = 0.0
                best_stem = ""
                raw_norm = f" {normalize_title_for_match(ref_raw)} " if ref_raw else ""
                clean_ref_sub = re.sub(r"^[A-Za-z0-9\-+]{2,14}\s*:\s*", "", ref_title).strip() if ref_title else ""
                for cand_stem, cand_node in nodes_by_stem.items():
                    if cand_stem == citing_stem:
                        continue
                    cand_year = cand_node.get("year_int")
                    if citing_year and cand_year and cand_year > citing_year + 1:
                        continue
                    if ref_year and cand_year and abs(ref_year - cand_year) > 1:
                        continue
                    cand_title = str(cand_node["title"] or "")
                    cand_sub = re.sub(r"^[A-Za-z0-9\-+]{2,14}\s*:\s*", "", cand_title).strip()
                    sim = 0.0
                    if ref_title and len(ref_title) >= 12:
                        sim = title_similarity(ref_title, cand_title)
                        if clean_ref_sub and cand_sub and len(cand_sub) >= 18:
                            sim = max(sim, title_similarity(clean_ref_sub, cand_sub))
                    # Fallback when Crossref reference_order backfilled the wrong title field,
                    # while the PDF's literal raw reference text contains the full paper title verbatim.
                    if sim < 0.90 and raw_norm:
                        cand_norm = normalize_title_for_match(cand_title)
                        if len(cand_norm) >= 28 and len(cand_norm.split()) >= 5 and f" {cand_norm} " in raw_norm:
                            sim = 0.96
                    if sim >= 0.90 and sim > best_sim:
                        best_sim = sim
                        best_stem = cand_stem
                if best_stem:
                    matched_stem = best_stem
                    match_method = "title"

            if not matched_stem:
                continue
            pair_key = (citing_stem, matched_stem)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            cited_node = nodes_by_stem[matched_stem]
            citing_node["out_degree"] += 1
            cited_node["in_degree"] += 1

            ctx = _extract_first_citing_context(md_by_stem.get(citing_stem), ref_num)
            edges.append(
                {
                    "citing_pdf": citing_node["pdf_name"],
                    "citing_display_name": citing_node["display_name"],
                    "citing_title": citing_node["title"],
                    "citing_year": citing_node["year"],
                    "citing_venue": citing_node["venue"],
                    "cited_pdf": cited_node["pdf_name"],
                    "cited_display_name": cited_node["display_name"],
                    "cited_title": cited_node["title"],
                    "cited_year": cited_node["year"],
                    "cited_venue": cited_node["venue"],
                    "ref_num": ref_num,
                    "match_method": match_method,
                    "citing_page": ctx["citing_page"],
                    "citing_heading": ctx["citing_heading"],
                    "citing_snippet": ctx["citing_snippet"],
                }
            )

    edges.sort(
        key=lambda e: (
            -int(_parse_year_int(e["citing_year"]) or 0),
            e["citing_display_name"].casefold(),
            int(e["ref_num"] or 0),
        )
    )
    node_list = []
    for node in nodes_by_stem.values():
        clean_node = {k: v for k, v in node.items() if k != "year_int"}
        node_list.append(clean_node)
    node_list.sort(
        key=lambda n: (
            -(int(n["in_degree"]) * 10 + int(n["out_degree"])),
            n["display_name"].casefold(),
        )
    )

    connected_count = sum(1 for n in node_list if (n["in_degree"] + n["out_degree"]) > 0)
    result = {
        "ok": True,
        "summary": {
            "total_papers": len(node_list),
            "connected_papers": connected_count,
            "edge_count": len(edges),
        },
        "nodes": node_list,
        "edges": edges,
    }

    with _GRAPH_LOCK:
        _GRAPH_CACHE = (sig, copy.deepcopy(result))
    return result


def clear_citation_graph_cache() -> None:
    global _GRAPH_CACHE
    with _GRAPH_LOCK:
        _GRAPH_CACHE = None
