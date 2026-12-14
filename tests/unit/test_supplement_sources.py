from __future__ import annotations

import pytest

from kb import evidence_precision as evidence
from kb.library_store import LibraryStore


def _hit(path, text="See Supplementary Note 2.", **meta):
    return {"text": text, "meta": {"source_path": path, **meta}}


def test_automatic_pairing_cannot_hide_a_competing_owner(monkeypatch, tmp_path):
    main = _hit("a/atlas.en.md")
    other = _hit("b/atlas.en.md")
    si = _hit("b/atlas_SI.en.md", "Supplementary Note 2. Other detector.")
    rows = [main, other, si]
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda _: rows)
    assert evidence.supplement_hits([main], tmp_path) == [main]
    assert evidence.supplement_hits([main], tmp_path, ["a/atlas.en.md"], allow_scoped_companion=True) == [main]
    rows.remove(other)
    assert evidence.supplement_hits([main], tmp_path, ["a/atlas.en.md"], allow_scoped_companion=True) == [main]
    for selection in ([], [{"sourcePath": "a/atlas.en.md"}], [{"sourcePath": "a/atlas.en.md"}, {"sourcePath": "c/atlas_SI.en.md"}]):
        assert evidence.supplement_hits([main], tmp_path, selection=selection, allow_scoped_companion=True) == [main]


def test_supplement_must_match_selected_paper_and_excerpt(monkeypatch, tmp_path):
    main = _hit("a/atlas.en.md")
    si = _hit("a/atlas_SI.en.md", "Supplementary Note 2. Details.", block_id="ch2")
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda _: [main, si])
    selection = [{"sourcePath": "a/atlas.en.md"}, {"sourcePath": "a/atlas_SI.en.md", "blockId": "ch1"}]
    assert evidence.supplement_hits([main], tmp_path, selection=selection) == [main]
    selection[1]["blockId"] = "ch2"
    result = evidence.supplement_hits([main], tmp_path, selection=selection)
    assert [h["text"] for h in result] == [main["text"], si["text"]]
    assert result[1]["meta"]["source_path"] == "a/atlas_SI.en.md"
    assert "supplementary_link" not in si["meta"]
    selection[1].update(libraryMatchStatus="ready", libraryMatchPath="other/paper.en.md")
    assert evidence.supplement_hits([main], tmp_path, selection=selection) == [main]


@pytest.mark.parametrize("configured", ["environment", "request"])
def test_library_titles_resolve_unique_markdown_and_conflicting_dois_reject(monkeypatch, tmp_path, configured):
    db = tmp_path / "index"
    library = tmp_path / "elsewhere" / "custom.sqlite3"
    store = LibraryStore(library)
    title = "Low flux imaging from a quantum detector"
    store.upsert("1" * 40, tmp_path / "zeta.pdf", {"title": title, "doi": "10.1000/detector"})
    supp_pdf = tmp_path / "file9987.pdf"
    meta = {"title": "Supplementary Information for " + title}
    store.upsert("2" * 40, supp_pdf, meta)
    main = _hit("markdown/zeta/zeta.en.md")
    si = _hit("markdown/file9987/file9987.en.md", "Supplementary Note 2. Calibration.")
    rows = [main, si]
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda _: rows)
    opts = {}
    if configured == "environment":
        monkeypatch.setenv("KB_LIBRARY_DB", str(library))
    else:
        opts["library_db_path"] = library
    assert evidence.supplement_hits([main], db, **opts)[1]["text"] == si["text"]
    store.set_citation_meta(supp_pdf, {**meta, "doi": "10.1000/another"})
    assert evidence.supplement_hits([main], db, **opts) == [main]
    store.set_citation_meta(supp_pdf, {**meta, "doi": "https://doi.org/10.1000/DETECTOR"})
    assert evidence.supplement_hits([main], db, **opts)[1]["text"] == si["text"]
    rows.append(_hit("other/zeta.en.md"))
    assert evidence.supplement_hits([main], db, **opts) == [main]
    assert not (db.parent / "library.sqlite3").exists()
