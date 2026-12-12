from __future__ import annotations

from pathlib import Path

from kb.retrieval_engine import _is_temp_source_path


def test_is_temp_source_path_allows_paths_under_kb_db_dir_even_if_tmp_named(tmp_path: Path, monkeypatch):
    db_dir = tmp_path / "tmp_reconvert_all_20260408"
    db_dir.mkdir(parents=True, exist_ok=True)
    md_path = db_dir / "Demo.en.md"
    md_path.write_text("# Demo\n", encoding="utf-8")

    monkeypatch.setenv("KB_DB_DIR", str(db_dir))
    assert _is_temp_source_path(str(md_path)) is False


def test_is_temp_source_path_still_filters_tmp_paths_outside_db_dir(tmp_path: Path, monkeypatch):
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "tmp_other" / "Doc.en.md"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_text("# Doc\n", encoding="utf-8")

    monkeypatch.setenv("KB_DB_DIR", str(db_dir))
    assert _is_temp_source_path(str(outside)) is True


def test_managed_markdown_and_index_roots_ignore_only_temporary_ancestors(tmp_path, monkeypatch):
    parent = tmp_path / "Temp" / "tmp_demo"
    for key, root in (("KB_MD_DIR", parent / "markdown"), ("KB_DB_DIR", parent / "db")):
        root.mkdir(parents=True)
        monkeypatch.setenv(key, str(root))
        assert not _is_temp_source_path(str(root / "paper" / "demo.en.md"))
        for artifact in ("Temp/draft.en.md", "tmp_cache/demo.md", "__upload__source.md",
                         "__pycache__/page.md", "paper/_tmp_demo.md", "paper/quality_report.en.md",
                         ".conversion_cache/paper.md", "paper/page_1_original_tables.md"):
            assert _is_temp_source_path(str(root / artifact)), artifact
        assert _is_temp_source_path(str(root.parent / (root.name + "_extra") / "Demo.md"))
        assert _is_temp_source_path(str(root / ".." / "other" / "Demo.md"))
    assert _is_temp_source_path(r"incoming\__upload__draft\paper.md")


def test_managed_library_does_not_return_uploads_or_blocked_pages_in_any_scope(tmp_path, monkeypatch):
    from kb.agent import tools
    from kb.evidence_funnel import diagnose_evidence_funnel
    from kb.store import save_docs_index, write_doc_chunks

    root = tmp_path / "Temp" / "private profile"
    db, md = root / "db", root / "markdown"
    md.mkdir(parents=True)
    monkeypatch.setenv("KB_DB_DIR", str(db))
    monkeypatch.setenv("KB_MD_DIR", str(md))
    papers = [str(md / name) for name in (
        "paper.md", "__upload__earlier.md", ".conversion_cache/preview.md", "tmp_preview/text.md", "broken.md",
    )]
    docs = {}
    for i, path in enumerate(papers):
        key = f"paper{i}"
        docs[key] = {"path": path, "index_status": "ready", "num_chunks": 1}
        write_doc_chunks(db, key, [{"id": key, "text": "Photometer calibration and range measurements.",
                                   "meta": {"source_path": path, "evidence_ready": i != 4}}])
    save_docs_index(db, docs)

    def sources(paths):
        hits = tools.retrieve_evidence("Photometer calibration", db_dir=db, source_paths=paths)["hits"]
        return [hit["meta"]["source_path"] for hit in hits]

    assert sources(None) == [papers[0]]
    assert sources(papers) == [papers[0]]
    assert sources(papers[1:]) == []
    assert sources([papers[0]]) == [papers[0]]
    assert sources(["__upload__earlier.md"]) == []

    for selected in (None, [papers[1]]):
        report = diagnose_evidence_funnel("Photometer calibration", db_dir=db, expected_source=papers[1],
                                          source_paths=selected)
        assert report["first_drop_stage"] == "temporary_source_filtered"
        assert report["stages"][1]["temporary_source_filtered_count"] == 1
