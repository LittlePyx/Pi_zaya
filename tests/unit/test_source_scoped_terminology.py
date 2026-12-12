from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from kb.agent import runner, tools
from kb.product_query_policy import merge_expanded_results, search_hits_with_fallback
from kb.retrieval_terms import StaleTermsError, local_term_queries, read_terms, save_terms
from kb.retriever import BM25Retriever


def _rows():
    return [
        {"id": "a", "text": "The detector measures timing jitter and has an active quenching circuit.",
         "meta": {"source_path": "first/detector.md", "chunk_id": "c1", "title": "Detector"}},
        {"id": "b", "text": "The second detector has high contrast, high contrast and high resolution.",
         "meta": {"source_path": "second/detector.md", "chunk_id": "c1", "title": "Detector"}},
    ]


def test_scope_does_not_depend_on_basename_or_title_substrings(monkeypatch, tmp_path):
    rows = _rows()
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)

    def search(paths):
        result = tools.retrieve_evidence("contrast detector", db_dir=tmp_path, source_paths=paths)
        return [h["id"] for h in result["hits"]]

    assert search(["first/detector.md"]) == ["a"]
    assert search([r"first\detector.md", "first/./detector.md"]) == ["a"]
    assert search(["missing/detector.md"]) == []
    assert search(["detector.md"]) == []
    assert search(["Detector"]) == []
    assert search([]) == []
    assert search([" "]) == []
    assert set(search(None)) == {"a", "b"}
    rows.pop()
    assert search(["detector.md"]) == ["a"]
    assert search(["missing/detector.md"]) == []


def test_post_retrieval_filter_preserves_rank_and_prefers_resolved_basket_paper():
    hits = _rows()
    selected = {"items": [{"sourcePath": "first/detector.md", "libraryMatchPath": "second/detector.md",
                            "libraryMatchStatus": "ready"}]}
    filtered, summary = runner._filter_hits_by_scope(hits, scope_context={"query_scope": "basket"},
                                                      selected_research_context=selected)
    assert filtered == hits[1:] and summary["after"] == 1
    filtered, _ = runner._filter_hits_by_scope(hits, scope_context={
        "query_scope": "current_paper", "current_source_path": "first/detector.md", "current_source_name": "Detector",
    })
    assert filtered == hits[:1]
    for scope in ("basket", "current_paper"):
        context = runner._build_scope_context(query_scope=scope)
        assert context["query_scope"] == scope
        assert not runner._filter_hits_by_scope(hits, scope_context=context)[0]


def test_rrf_source_identity_and_missing_ids():
    a, b = _rows()
    a2 = {**a, "meta": {**a["meta"], "source_path": r"first\detector.md"}}
    hits, scores = merge_expanded_results([([b, a, a2], [], "one"), ([a2], [], "two")], top_k=4)
    assert [h["id"] for h in hits] == ["a", "b"]
    assert scores[0] == pytest.approx(1 / 21 + 1 / 20)
    prefix = "Same abstract prefix. " * 10
    hits, _ = merge_expanded_results([([{"text": prefix + "A"}, {"text": prefix + "B"}], [], "one")], 2)
    assert len(hits) == 2


def test_literal_aliases_longest_boundary_no_chaining_or_other_library(tmp_path):
    groups = [["抖动", "jitter"], ["时间抖动", "timing jitter", "TJ"], ["C++", "语言甲"]]
    save_terms(tmp_path, groups, read_terms(tmp_path)["revision"])
    assert local_term_queries(tmp_path, "如何测量时间抖动？") == ["timing jitter", "TJ"]
    assert local_term_queries(tmp_path, "如何测量TJ？") == ["时间抖动", "timing jitter"]
    assert local_term_queries(tmp_path, "ATJ and TJ2") == []
    assert local_term_queries(tmp_path, "C++") == ["语言甲"]
    assert local_term_queries(tmp_path, "Time\nQUERY SCOPE: TJ") == []
    assert local_term_queries(tmp_path / "other", "TJ") == []
    assert read_terms(tmp_path)["groups"] == groups
    save_terms(tmp_path, [], read_terms(tmp_path)["revision"])
    assert not local_term_queries(tmp_path, "TJ")


@pytest.mark.parametrize("invalid", [
    [["ab"]], [["ab", "AB"]], [["ab", "cd"], ["ｅｆ", "ＥＦ"]], [["abc", "xy\nz"]],
    [["ab", "x" * 81]], [["ab", "https://example.com"]], [["ab", 4]], [["123", "456"]],
    [["ab", "abc", "def", "ghi", "jkl", "mno", "pqr"]], [["ab", "cd"]] * 129,
])
def test_invalid_entries_never_replace_existing_terms(tmp_path, invalid):
    before = save_terms(tmp_path, [["dark count", "暗计数"]], read_terms(tmp_path)["revision"])
    with pytest.raises(ValueError):
        save_terms(tmp_path, invalid, before["revision"])
    assert read_terms(tmp_path) == before


def test_two_tabs_cannot_silently_overwrite_or_replace_damaged_file(tmp_path):
    revision = read_terms(tmp_path)["revision"]

    def edit(letter):
        try:
            save_terms(tmp_path, [[letter, "暗计数"]], revision)
            return "ok"
        except StaleTermsError:
            return "stale"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(edit, ["alpha", "beta"])) == ["ok", "stale"]
    path = tmp_path / "retrieval_terms.json"
    path.write_text("{", encoding="utf-8")
    assert local_term_queries(tmp_path, "暗计数") == []
    with pytest.raises(ValueError):
        save_terms(tmp_path, [], revision)
    assert path.read_text(encoding="utf-8") == "{"


def test_terms_reach_scoped_local_search_without_leaking_aliases_to_remote_expansion(tmp_path, monkeypatch):
    import kb.product_query_policy as policy

    rows = _rows()
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    seen = []
    monkeypatch.setattr(policy, "translate_query_for_search", lambda _, text: seen.append(text))
    save_terms(tmp_path, [["光时差", "timing jitter"], ["无关名字", "private unused value"]], read_terms(tmp_path)["revision"])
    hits, _, used, _, variants = search_hits_with_fallback(
        "光时差", BM25Retriever(rows), 4, SimpleNamespace(db_dir=tmp_path), allow_expand=True,
    )
    assert used == "光时差" and hits[0]["id"] == "a"
    assert variants == ["光时差"] and seen == ["光时差"]
    assert not hits[0].get("_expansion_variants")
    assert "private unused value" not in json.dumps(hits)
    assert tools.retrieve_evidence("光时差", db_dir=tmp_path, source_paths=["first/detector.md"])["hits"][0]["id"] == "a"
    assert not tools.retrieve_evidence("光时差", db_dir=tmp_path, source_paths=["second/detector.md"])["hits"]


def test_management_only_api_read_edit_and_stale_revision(monkeypatch, tmp_path):
    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient

    from api.internal_access import require_management_api
    from api.routers import settings

    monkeypatch.setattr(settings, "get_settings", lambda: SimpleNamespace(db_dir=tmp_path))
    app = FastAPI()
    app.include_router(settings.router)
    endpoint = "/api/settings/retrieval-terms"

    def forbidden():
        raise HTTPException(403)

    app.dependency_overrides[require_management_api] = forbidden
    with TestClient(app) as client:
        assert client.get(endpoint).status_code == 403
        assert client.patch(endpoint, json={}).status_code == 403
        app.dependency_overrides[require_management_api] = lambda: None
        original = client.get(endpoint).json()
        assert original["groups"] == []
        body = {**original, "groups": [["暗计数率", "dark count rate"]]}
        assert client.patch(endpoint, json=body).status_code == 200
        assert client.patch(endpoint, json=body).status_code == 409
        assert client.patch(endpoint, json={**original, "groups": [["ab", "AB"]]}).status_code == 422
        assert client.get(endpoint).json()["groups"] == body["groups"]


def test_diagnostic_scope_and_citation_indices_match_the_offline_turn(tmp_path):
    from kb.evidence_funnel import diagnose_evidence_funnel
    from kb.store import save_docs_index, write_doc_chunks

    for key, row in zip(["a", "b"], _rows()):
        write_doc_chunks(tmp_path, key, [row])
    save_docs_index(tmp_path, {key: {"num_chunks": 1} for key in ("a", "b")})
    save_terms(tmp_path, [["光时差", "timing jitter"]], read_terms(tmp_path)["revision"])

    def diagnose(paths):
        return diagnose_evidence_funnel(
            "光时差", db_dir=tmp_path, query_scope="basket", source_paths=paths, run_agent=True,
            expected_source="first/detector.md", expected_terms=["timing jitter"],
        )

    for paths in ([], ["detector.md"], ["second/detector.md"]):
        report = diagnose(paths)
        assert report["first_drop_stage"] == "scope_filtered"
        assert report["stages"][1]["matching_raw_hit_count"] == 0
    report = diagnose(["first/detector.md"])
    assert report["first_drop_stage"] == "none", report["stages"]
    assert report["stages"][3]["cited_matching_indices"] == [1]


def test_explicit_block_wins_over_similar_titles_headings_and_repeated_text(monkeypatch, tmp_path):
    from kb.task_runtime import _filter_hits_for_selected_research_context

    one, two = "left/same-detector.en.md", "right/same-detector.en.md"

    def row(path, block):
        return {"id": block, "text": "The same detector was measured for timing jitter.",
                "meta": {"source_path": path, "block_id": block, "heading_path": "Methods"}}

    hits = [row(one, "other"), row(two, "selected"), row(one, "selected")]
    items = [{"sourcePath": one, "kind": "reader_selection", "blockId": "selected",
              "headingPath": "Methods", "excerpt": hits[0]["text"]}]
    assert _filter_hits_for_selected_research_context(hits, items)[0] == hits[-1:]
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: hits)
    result = runner.run_research_agent(
        "timing jitter", db_dir=tmp_path, query_scope="basket", selected_research_context={"items": items}, top_k=1,
    )
    assert [(h["meta"]["source_path"], h["meta"]["block_id"]) for h in result["hits"]] == [(one, "selected")]
    items.append({**items[0], "blockId": "other"})
    assert _filter_hits_for_selected_research_context(hits, items)[0] == hits[::2]
    assert runner._filter_hits_by_scope(
        hits, scope_context={"query_scope": "basket"}, selected_research_context={"items": items},
    )[0] == hits[::2]


def test_missing_coordinates_require_a_matching_excerpt():
    from kb.retrieval_source_scope import selected_anchor_matches

    item = {"kind": "reader_selection", "blockId": "p1", "excerpt": "Timing jitter was measured."}
    assert selected_anchor_matches({"text": "Timing jitter was measured. Further results."}, item) is True
    assert selected_anchor_matches({"text": "Different method."}, item) is False
    assert selected_anchor_matches({"meta": {"block_ids": ["p0", "p1"]}}, item) is True
    assert selected_anchor_matches({"meta": {"block_id": "p1", "anchor_id": "row-2"}},
                                   {**item, "anchorId": "row-1"}) is False


@pytest.mark.parametrize(("scope", "error"), [
    ("shelf", "selected_basket_unavailable"), ("current_paper", "selected_paper_unavailable"),
])
def test_stale_selection_is_rejected_before_recording_or_scheduling(tmp_path, monkeypatch, scope, error):
    from fastapi import HTTPException
    from api.routers import generate

    store = SimpleNamespace(get_conversation=lambda _: {"mode": "normal"})
    monkeypatch.setattr(generate, "get_settings", lambda: SimpleNamespace(db_dir=tmp_path, chat_db_path=tmp_path / "x"))
    monkeypatch.setattr(generate, "get_chat_store", lambda: store)
    monkeypatch.setattr(generate, "load_prefs", lambda: {})
    monkeypatch.setattr(generate, "_gen_has_running_for_conversation", lambda *a, **kw: False)
    body = generate.GenerateBody(conv_id="test", prompt="Check this.", query_scope=scope,
                                 prompt_context={"items": [{"title": " "}]})
    with pytest.raises(HTTPException) as raised:
        generate.start_generation(body)
    assert raised.value.status_code == 400 and raised.value.detail == error


def test_quarantined_page_disclosure_follows_selected_and_cited_sources(tmp_path):
    from kb.quarantined_page_disclosure import collect_excluded_page_sources
    from kb.store import save_docs_index

    a, b = "a/detector.en.md", "b/detector.en.md"
    save_docs_index(tmp_path, {
        "a": {"path": a, "num_chunks": 1},
        "b": {"path": b, "num_chunks": 1, "index_status": "quality_degraded",
              "quality_gate": {"indexable": True, "evidence_unreliable_pages": [7]}},
    })

    def warnings(path):
        return collect_excluded_page_sources(
            db_dir=tmp_path, scope_context={"query_scope": "current_paper", "current_source_path": path,
                                            "current_source_name": "detector"},
        )

    assert not warnings(a) and not warnings("detector") and not warnings("missing/detector.en.md")
    assert warnings(b)[0]["excluded_pages"] == [7]
    hits = [{"meta": {"source_path": path, "source_name": "detector"}} for path in [a, b]]
    assert not collect_excluded_page_sources(db_dir=tmp_path, hits=hits, answer="First [1].")
    rows = collect_excluded_page_sources(db_dir=tmp_path, hits=hits, answer="Both [1, 2].")
    assert [row["source_path"] for row in rows] == [b]
    basket = {"items": [{"sourcePath": b, "libraryMatchPath": a, "libraryMatchStatus": "ready"}]}
    assert not collect_excluded_page_sources(db_dir=tmp_path, scope_context={"query_scope": "basket"},
                                             selected_research_context=basket)
