from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
import api.routers.library_metadata as library_metadata_router
from kb.config import Settings
from kb.library_paths import LibraryPaths
from kb.library_store import LibraryStore
from kb.reader_doc_cache import clear_reader_doc_cache, get_or_build_cached_reader_doc
from kb.retriever_cache import clear_retriever_cache, get_cached_corpus_chunks, get_cached_retriever
from kb.store import load_docs_index, save_docs_index, write_doc_chunks


def _make_isolated_settings(tmp_path: Path) -> tuple[Settings, LibraryPaths]:
    pdf_dir = tmp_path / "pdfs"
    md_dir = tmp_path / "mds"
    db_dir = tmp_path / "db"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        text_api_key=None,
        text_base_url="https://api.example.com/v1",
        text_model="deepseek-chat",
        vision_api_key=None,
        vision_base_url="https://api.example.com/v1",
        vision_model="qwen-vl",
        db_dir=db_dir,
        chat_db_path=tmp_path / "chat.sqlite3",
        library_db_path=tmp_path / "library.sqlite3",
        timeout_s=5.0,
        max_retries=0,
    )
    paths = LibraryPaths(pdf_dir=pdf_dir, md_dir=md_dir, pdf_source="test", md_source="test")
    return settings, paths


def test_library_metadata_audit_enrichment_and_override_endpoints(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings, dirs = _make_isolated_settings(tmp_path)
    monkeypatch.setattr(library_metadata_router, "get_settings", lambda: settings)
    monkeypatch.setattr(library_metadata_router, "_resolved_dirs", lambda: dirs)

    # Paper 1: in pdf_dir + md_dir, not yet in LibraryStore
    pdf1 = dirs.pdf_dir / "OE-2020-Single-pixel imaging 12 years on a review.pdf"
    pdf1.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")
    md1_folder = dirs.md_dir / pdf1.stem
    md1_folder.mkdir(parents=True, exist_ok=True)
    (md1_folder / f"{pdf1.stem}.en.md").write_text(
        "\n".join(
            [
                "<!-- kb_page: 1 -->",
                "# Single-pixel imaging 12 years on: a review",
                "[Building simpler, smaller, less-expensive digital cameras]",
                "GRAHAM M. GIBSON, 1,∗ STEVEN D. JOHNSON, 1 AND MILES J. PADGETT 1",
                "School of Physics and Astronomy, University of Glasgow",
                "https://doi.org/10.1364/OE.403195",
                "## Abstract",
                "Single-pixel imaging review.",
            ]
        ),
        encoding="utf-8",
    )

    # Paper 2: in LibraryStore with placeholder [Unknown Authors] and arXiv ID in markdown
    pdf2 = dirs.pdf_dir / "arXiv-Quantum correlation light-field microscope.pdf"
    pdf2.write_bytes(b"%PDF-1.4\n2 0 obj\n<<>>\nendobj\n%%EOF\n")
    md2_folder = dirs.md_dir / pdf2.stem
    md2_folder.mkdir(parents=True, exist_ok=True)
    (md2_folder / f"{pdf2.stem}.en.md").write_text(
        "\n".join(
            [
                "<!-- kb_page: 1 -->",
                "arXiv:2408.09123v2 [physics.optics]",
                "# Quantum correlation light-field microscope",
                "## Abstract",
                "Light-field microscopy.",
            ]
        ),
        encoding="utf-8",
    )
    lib_store = LibraryStore(settings.library_db_path)
    lib_store.upsert(
        "sha1-paper2",
        pdf2,
        citation_meta={
            "title": "Quantum correlation light-field microscope",
            "authors": "[Unknown Authors]",
            "_kb_doc_id": "keep-internal-id",
        },
    )

    monkeypatch.setattr(
        "kb.library_metadata_audit.fetch_best_crossref_meta",
        lambda **kwargs: {
            "authors": "Zhang Wei, Li Ming",
            "year": "2024",
            "venue": "arXiv",
            "doi": "10.48550/arXiv.2408.09123",
        }
        if "Quantum correlation" in str(kwargs.get("query_title") or "")
        else None,
    )

    with TestClient(app) as client:
        audit_res = client.get("/api/library/metadata/audit")
        assert audit_res.status_code == 200
        audit_data = audit_res.json()
        assert audit_data["summary"]["total"] == 2
        assert audit_data["summary"]["incomplete"] == 2

        by_name = {item["pdf_name"]: item for item in audit_data["items"]}
        oe_item = by_name[pdf1.name]
        assert oe_item["suggested"]["venue"] == "Optics Express"
        assert oe_item["suggested"]["year"] == "2020"
        assert oe_item["suggested"]["doi"] == "10.1364/OE.403195"
        assert "GRAHAM M. GIBSON" in oe_item["suggested"]["authors"]
        assert "less-expensive" not in oe_item["suggested"]["authors"]

        arxiv_item = by_name[pdf2.name]
        assert "authors" in arxiv_item["missing_fields"]
        assert arxiv_item["suggested"]["doi"] == "10.48550/arXiv.2408.09123"
        assert arxiv_item["suggested"]["year"] == "2024"

        enrich_res = client.post(
            "/api/library/metadata/enrich",
            json={"use_crossref": True, "apply": True},
        )
        assert enrich_res.status_code == 200
        enrich_data = enrich_res.json()
        assert enrich_data["updated_count"] == 2
        assert enrich_data["crossref_hits"] == 1
        assert enrich_data["audit"]["summary"]["complete"] == 2

        save_res = client.post(
            "/api/library/metadata/save",
            json={
                "pdf_name": pdf2.name,
                "title": "Quantum Correlation Light-Field Microscope (Curated)",
                "authors": "Zhang W., Li M.",
                "year": "2024",
                "venue": "Nature Photonics",
                "doi": "10.1038/s41566-024-00001-x",
            },
        )
        assert save_res.status_code == 200
        saved_payload = save_res.json()
        assert saved_payload["item"]["current"]["venue"] == "Nature Photonics"
        assert saved_payload["item"]["status"] == "complete"

    persisted_meta = lib_store.get_citation_meta(pdf2)
    assert persisted_meta is not None
    assert persisted_meta["_kb_doc_id"] == "keep-internal-id"
    assert persisted_meta["venue"] == "Nature Photonics"


def test_cached_corpus_chunks_isolation_and_reader_doc_lru_invalidation(tmp_path: Path) -> None:
    clear_retriever_cache()
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    write_doc_chunks(
        db_dir,
        "doc-1",
        [{"text": "Compressive single-pixel camera measurement", "meta": {"source_path": "doc-1.pdf"}}],
    )
    docs = load_docs_index(db_dir)
    docs["doc-1"] = {"path": "doc-1.md", "index_status": "ready", "num_chunks": 1}
    save_docs_index(db_dir, docs)

    _, _, first_hit = get_cached_retriever(db_dir)
    assert first_hit is False
    copied_a = get_cached_corpus_chunks(db_dir)
    copied_a[0]["meta"]["mutated"] = True
    copied_b = get_cached_corpus_chunks(db_dir)
    assert "mutated" not in copied_b[0]["meta"]

    clear_reader_doc_cache()
    md_file = tmp_path / "sample.en.md"
    lib_db = tmp_path / "library.sqlite3"
    md_file.write_text("# Sample\n\nBody v1.", encoding="utf-8")
    lib_db.write_bytes(b"sqlite-v1")

    build_calls = 0

    def _builder():
        nonlocal build_calls
        build_calls += 1
        return {"markdown": md_file.read_text(encoding="utf-8"), "blocks": [{"id": "b1"}]}

    payload1, hit1 = get_or_build_cached_reader_doc(
        md_path=md_file,
        library_db_path=lib_db,
        references_index_path=None,
        asset_roots=[tmp_path],
        builder=_builder,
    )
    assert hit1 is False
    assert build_calls == 1
    payload1["blocks"].append({"id": "mutated"})

    payload2, hit2 = get_or_build_cached_reader_doc(
        md_path=md_file,
        library_db_path=lib_db,
        references_index_path=None,
        asset_roots=[tmp_path],
        builder=_builder,
    )
    assert hit2 is True
    assert build_calls == 1
    assert len(payload2["blocks"]) == 1

    # Touching library_db invalidates the cached reader doc immediately
    lib_db.write_bytes(b"sqlite-v2-grown")
    st = lib_db.stat()
    os.utime(lib_db, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    payload3, hit3 = get_or_build_cached_reader_doc(
        md_path=md_file,
        library_db_path=lib_db,
        references_index_path=None,
        asset_roots=[tmp_path],
        builder=_builder,
    )
    assert hit3 is False
    assert build_calls == 2
    assert payload3["markdown"] == "# Sample\n\nBody v1."
