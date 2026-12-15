from __future__ import annotations

from pathlib import Path

import pytest

from api.routers import references as router
from kb import reference_index as ri
from kb.converter import structured_indices as si
from kb.reference_context import lookup_cited_reference, rows_for_evidence
from kb.reference_sections import reference_scopes


PAPER = """# Trial
<!-- kb_page: 1 -->
## Results

This trial uses the primary collection in [1].

## References

[1] Adams A. The primary collection of red samples. Journal A, 2018.

[2] Ahmed B. Another group of red samples. Journal A, 2019.

<!-- kb_page: 2 -->
## Supplementary materials

### Controls

The extra collection of green samples is detailed in [1].

<!-- kb_page: 3 -->
## References

[1] Brown B. Extra collection of green samples. Journal B, 2020.
"""


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "md" / "trial.md"
    path.parent.mkdir()
    path.write_text(PAPER, encoding="utf-8")
    return path


def _index(monkeypatch, path: Path) -> dict:
    db = path.parent.parent / "db"
    monkeypatch.setattr(ri, "_iter_md_files", lambda *a, **kw: [path])
    monkeypatch.setattr(ri, "_crossref_preflight_ok", lambda **kwargs: False)
    ri.build_reference_index(src_root=path.parent, db_dir=db, enable_title_lookup=False, crossref_time_budget_s=0)
    return ri.load_reference_index(db)


def test_catalog_distinguishes_printed_numbers_without_inventing_ones():
    cat = ri.build_reference_catalog_from_md(PAPER)
    extra, = cat["supplementary_sections"]
    assert (cat["ref_count"], extra["ref_count"], cat["total_ref_count"]) == (2, 1, 3)
    assert extra["start_page"] == 2 and extra["end_page"] == 3 and not extra["shared_start"]
    assert extra["refs"][0]["source_page"] == 3
    assert cat["refs"][0]["reference_entry_id"] != extra["refs"][0]["reference_entry_id"]
    assert "Adams" in ri.extract_references_map_from_md(PAPER)[1]
    extra_map = ri.extract_references_map_from_md(PAPER, source_page=2)
    assert set(extra_map) == {1} and "Brown" in extra_map[1]
    assert reference_scopes(PAPER)[0].last_page == 1


def test_index_and_structured_mentions_are_bound_to_each_start_line(source, monkeypatch):
    index = _index(monkeypatch, source)
    assert "Adams" in ri.resolve_reference_entry(index, str(source), 1, source_page=1)["ref"]["raw"]
    row = ri.resolve_reference_entry(index, str(source), 1, source_page=2)["ref"]
    assert row["match_method"] == "supplementary_catalog" and row["source_page"] == 3
    assert not ri.resolve_reference_entry(index, str(source), 2, source_page=3)
    assert not ri.resolve_reference_entry(index, str(source), 1, source_page=4)
    assert not ri.extract_references_map_from_md(PAPER, source_page=4)
    assert not ri.resolve_reference_entry(index, str(source), 1, reference_scope="supplement_88")
    blocks = si.build_source_blocks(PAPER, doc_id="trial")
    payload = si._build_reference_index_payload(source, PAPER, blocks=blocks)
    extra, = payload["supplementary_sections"]
    assert payload["total_ref_count"] == 3
    for part, word, page in ((payload, "primary", 1), (extra, "green", 3)):
        item = part["references"][0]
        assert item["mention_count"] == 1 and item["source_page"] == page
        assert word in item["first_citation_context"]
    # The right number of records in a stale catalog is insufficient.
    revised = PAPER.replace("Adams A.", "Flynn X.").replace("Brown B.", "Cook K.")
    source.write_text(revised, encoding="utf-8")
    index = _index(monkeypatch, source)
    assert "Flynn" in ri.resolve_reference_entry(index, str(source), 1, source_page=1)["ref"]["raw"]
    assert "Cook" in ri.resolve_reference_entry(index, str(source), 1, source_page=3)["ref"]["raw"]


def test_reader_details_keep_disjoint_anchors_and_ignore_old_ordinals(source, monkeypatch):
    monkeypatch.setattr(router, "_reader_reference_index_data", lambda: {})
    monkeypatch.setattr(router, "_lib_store", lambda: None)
    monkeypatch.setattr(router, "load_prefs", lambda: {"ui_locale": "zh"})
    monkeypatch.setattr(router, "resolve_reference_entry",
                        lambda *a, **kw: {"ref": {"raw": "old entry", "title": "Wrong title", "doi": "10.1000/wrong"}})
    details = router._reader_reference_cite_details(
        PAPER, source_path=str(source), source_name=source.name, md_path=source, doc_hash="trial",
    )
    assert len({item["anchor"] for item in details}) == 3
    first, other = [item for item in details if item["num"] == 1]
    assert first["reference_scope"] == "main" and first["page_start"] == 1
    assert other["reference_scope"] == "supplement_1" and other["page_start"] == 3
    assert first["reference_next_scope_line"] == other["reference_scope_line"]
    assert "reference_next_scope_line" not in other
    assert PAPER.splitlines()[other["reference_scope_line"] - 1].startswith("## Supplementary")
    assert "Adams" in first["raw"] and "Brown" in other["raw"]
    assert all(item.get("doi") != "10.1000/wrong" for item in details)


@pytest.mark.parametrize("indexed", [False, True])
def test_chat_only_resolves_an_unambiguous_citing_section(source, monkeypatch, indexed):
    path = str(source)
    index = _index(monkeypatch, source) if indexed else {}

    def hit(page, n=1, end=0):
        return {"meta": {"source_path": path, "page_start": page, "page_end": end}, "text": f"Method [{n}]."}

    def resolve(*hits, num=1):
        result, scoped = lookup_cited_reference(ri.resolve_reference_entry, index, path, num, list(hits))
        assert scoped
        return result["ref"]["raw"] if result else ""

    assert "Adams" in resolve(hit(1))
    assert "Brown" in resolve(hit(2), hit(3))
    assert "Brown" in resolve(hit(1, 2), hit(2))
    assert not resolve(hit(1), hit(2))
    assert not resolve(hit(0))
    assert not resolve(hit(1, end=2))
    assert not resolve(hit("unknown"))
    assert not resolve(hit(float("inf")))
    assert not resolve(hit(4))
    assert not resolve(hit(2, end=5))
    assert not resolve(hit(3, 2), num=2)
    assert not resolve()
    assert rows_for_evidence(index, path, [hit(1), hit(2)]) == {}


def test_shared_and_unmarked_pages_require_an_explicit_section(source, monkeypatch):
    shared = PAPER.replace("<!-- kb_page: 2 -->", "Last text of the main paper.")
    source.write_text(shared, encoding="utf-8")
    index = _index(monkeypatch, source)
    assert not ri.extract_references_map_from_md(shared, source_page=1)
    assert not ri.resolve_reference_entry(index, str(source), 1, source_page=1)
    assert "Brown" in ri.resolve_reference_entry(index, str(source), 1, reference_scope="supplement_1")["ref"]["raw"]
    assert not ri.extract_references_map_from_md(shared.replace("<!-- kb_page: 1 -->", ""), source_page=1)


def test_fenced_headings_repeated_headers_and_continuing_numbers():
    snippet = "~~~md\n## Supplementary material\n## References\n[1] Wrong fictitious source. 1990.\n~~~\n"
    groups = reference_scopes(PAPER.replace("## Supplementary materials", snippet + "## Supplementary materials"))
    assert len(groups) == 2 and "Wrong" not in groups[0].text
    assert groups[1].line == reference_scopes(PAPER)[1].line + 5
    main = PAPER.split("<!-- kb_page: 2 -->")[0]
    assert len(reference_scopes(main + "\n## References\n[3] Additional work.")) == 1
    assert len(reference_scopes(PAPER.replace("[1] Brown", "[3] Brown"))) == 1
    direct = main + "\n## Supplementary references\n[1] Brown B. Extra work published in 2021.\n"
    assert ri.build_reference_catalog_from_md(direct)["total_ref_count"] == 3


def test_unindexed_synthetic_or_unverifiable_list_cannot_fall_back_to_a_stale_numeric_row(source):
    from kb.reference_index_fs import _norm_source_key

    path = str(source)
    hit = {"meta": {"source_path": path, "page": 1}, "text": "Observation [1]."}
    index = {"docs": {_norm_source_key(path): {"refs": {"1": {"raw": "unrelated"}}}}}
    for text in (
        "## References\n\nAlice Harris and Daniel Norton. 2013. The first observation of the sky.\n\n"
        "John Smith and Anita Peters. 2016. A survey of deep space. Nature 20, 1-6.\n",
        "x" * 1_500_001 + "\n" + PAPER,
    ):
        source.write_text(text, encoding="utf-8")
        assert lookup_cited_reference(ri.resolve_reference_entry, index, path, 1, [hit]) == (None, True)


def test_reader_boundaries_survive_an_empty_or_truncated_supplement(monkeypatch):
    from api import reader_reference_scopes as reader

    expected = reference_scopes(PAPER)[1].line
    empty = PAPER[:PAPER.index("[1] Brown")]
    main = reader.reader_references(empty)
    assert len(main) == 2
    assert all(r.fields()["reference_next_scope_line"] == expected for r in main)
    monkeypatch.setattr(reader, "build_reference_catalog_from_md", lambda _: {
        "refs": [{"reference_number": n} for n in range(1, 601)],
        "supplementary_sections": [{"refs": [{"reference_number": 1}]}],
    })
    rows = reader.reader_references(PAPER)
    assert len(rows) == 600
    assert all(r.fields()["reference_next_scope_line"] == expected for r in rows)


AUTHOR_LIST = """Alice Harris and Daniel Norton. 2013. The first observation of the sky.

John Smith and Anita Peters. 2016. A survey of deep space. Nature 20, 1-6.
"""


def test_unprinted_ordinals_remain_searchable_but_do_not_create_numbered_cards(source, monkeypatch):
    text = PAPER[:PAPER.index("[1] Adams")] + AUTHOR_LIST
    source.write_text(text, encoding="utf-8")
    rows = ri.build_reference_catalog_from_md(text)["refs"]
    assert len(rows) == 2 and all(row["synthetic_reference_number"] for row in rows)
    assert "Harris" in rows[0]["authors"] and rows[1]["year"] == "2016"
    monkeypatch.setattr(router, "_reader_reference_index_data", lambda: pytest.fail("no printed links to resolve"))
    assert router._reader_reference_cite_details(
        text, source_path=str(source), source_name=source.name, md_path=source, doc_hash="trial",
    ) == []


def test_unprinted_ordinals_do_not_consume_link_slots_or_reuse_adjacent_scope_numbers(monkeypatch):
    from api import reader_reference_scopes as reader

    start = PAPER.index("[1] Adams")
    middle = PAPER.index("<!-- kb_page: 2 -->")
    unnumbered_main = PAPER[:start] + AUTHOR_LIST + "\n" + PAPER[middle:]
    links = reader.reader_references(unnumbered_main)
    assert [(r.scope.key, r.number) for r in links] == [("supplement_1", 1)]
    assert "Brown" in links[0].entry["reference_text"]
    assert links[0].fields()["reference_scope_line"] == reference_scopes(unnumbered_main)[1].line
    unnumbered_supplement = PAPER[:PAPER.index("[1] Brown")] + AUTHOR_LIST
    links = reader.reader_references(unnumbered_supplement)
    assert [(r.scope.key, r.number) for r in links] == [("main", 1), ("main", 2)]
    assert all(r.next_scope_line == reference_scopes(unnumbered_supplement)[1].line for r in links)

    monkeypatch.setattr(reader, "build_reference_catalog_from_md", lambda _: {
        "refs": [{"reference_number": n, "synthetic_reference_number": True} for n in range(1, 601)],
        "supplementary_sections": [{"refs": [{"reference_number": 1}]}],
    })
    links = reader.reader_references(PAPER)
    assert [(r.scope.key, r.number) for r in links] == [("supplement_1", 1)]
