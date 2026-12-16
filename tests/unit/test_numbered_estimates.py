from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kb.agent import tools
from kb.agent.runner import _prepare_scoped_evidence
from kb.numbered_estimates import verified_estimate
from kb.retriever import BM25Retriever


_FIRST = "$v_{s}$ = (1.20 ± 0.07) ms (90 %, high power), (14a)"
_SECOND = "$v_{s}$ = $1.77^{+0.24}_{-0.03}$ ms (95 %, low power). (14b)"
_OTHER = "$q_{a}$ < 4.20 eV (95 %, control). (14b)"


def _row(text, path="A.md", page=5, **info):
    return dict(id=path+str(page), text=text, meta=dict(source_path=path, page_start=page, page_end=page, **info))


@pytest.fixture
def run(tmp_path, monkeypatch):
    def call(chunks, query, *, sources=None, selection=None, aliases=None, exact=False, model=False, top_k=6):
        saved = deepcopy(chunks)
        monkeypatch.setattr(tools, "load_all_chunks", lambda _: chunks)
        monkeypatch.setattr(tools, "local_term_expansion", lambda *args: (aliases or [], exact))
        search = Mock(return_value=([], [], query, False, []))
        monkeypatch.setattr(tools, "search_hits_with_fallback", search)
        result = tools.retrieve_evidence(query, db_dir=tmp_path, source_paths=sources, selection=selection,
                                         settings=SimpleNamespace(text_api_key="key" if model else ""),
                                         top_k=top_k)
        assert search.call_count == 1
        assert len(result["hits"]) == len(result["scores"]) <= top_k and chunks == saved
        return result
    return call


def test_same_scope_local_lookups_do_not_need_any_bm25_term_in_the_rhs(run, tmp_path):
    rows = [_row(_FIRST+"\n"+_SECOND), _row(_SECOND)]
    q = "请核实公式（14b）的结果及其置信水平。"
    result = run(rows, q)
    hit, = result["hits"]
    assert verified_estimate(hit, _SECOND) and not verified_estimate(hit, _FIRST)
    assert tools._extract_readable_evidence_sentence(hit) == _SECOND
    changed = deepcopy(hit)
    changed["meta"]["citation_plan_evidence_quote"] = _SECOND.replace("95 %", "99 %")
    assert not tools._extract_readable_evidence_sentence(changed)
    assert not tools._extract_readable_evidence_sentence(hit, max_chars=19)
    _, confidence = _prepare_scoped_evidence(q, [hit], result, {"query_scope": "library"}, tmp_path, None)
    assert confidence["usable_hits"] == [hit] and confidence["signals"][0]["metadata_signal"]
    rendered = tools._fallback_grounded_answer(q, confidence["usable_hits"])
    assert _SECOND in rendered and _FIRST not in rendered


def test_both_subnumbers_from_the_same_index_entry_and_their_physical_order_survive(run):
    rows = [_row(_FIRST+"\n"+_SECOND), _row(_SECOND), _row(_OTHER, "B.md", 8)]
    q = "Compare Eqs. (14a) and (14b)."
    hits = run(rows, q)["hits"]
    assert [h["meta"]["equation_tag"] for h in hits] == ["14a", "14b"]
    assert [h["meta"]["citation_plan_evidence_quote"] for h in hits] == [_FIRST, _SECOND]
    assert all(h["meta"]["source_path"] == "A.md" for h in hits)
    assert run(rows, q, top_k=1)["hits"] == []
    assert run([_row(_FIRST), _row(_OTHER, "B.md")], q)["hits"] == []


def test_same_number_in_two_papers_is_not_a_license_to_mix_columns_or_sources(run):
    rows = [_row(_SECOND), _row(_OTHER, "B.md", 8)]
    q = "What result is reported in Eq. (14b)?"
    hits = run(rows, q)["hits"]
    answer = tools._fallback_grounded_answer(q, hits)
    assert _SECOND in answer and _OTHER in answer and "Several papers" in answer
    assert [_SECOND, _OTHER] == [h["meta"]["citation_plan_evidence_quote"] for h in hits]
    selected = run(rows, q, sources=["B.md"])["hits"]
    assert [h["meta"]["source_path"] for h in selected] == ["B.md"]
    assert selected == run(rows, "What does Equation (14b) on page 8 report?")["hits"]


def test_basket_cannot_borrow_a_different_equation_from_the_same_chunk(run):
    entry = {"sourcePath": "A.md", "excerpt": _FIRST, "kind": "reader_selection"}
    source = [_row(_FIRST+"\n"+_SECOND)]
    args = dict(selection=[entry], sources=["A.md"])
    assert run(source, "公式（14a）给出的数值是多少？", **args)["hits"]
    result = run(source, "公式（14b）给出的数值是多少？", **args)
    assert not result["hits"] and result["estimate_outside_selection"]


@pytest.mark.parametrize("row", [
    _row(_SECOND, evidence_ready=False), _row(_SECOND, heading_path="References"),
    _row(_SECOND, structured_kind="table_row"), _row(_SECOND, page=0),
    _row("People referring to " + _SECOND), _row("~~~\n"+_SECOND+"\n~~~"),
    _row(_SECOND, citation_plan_evidence_quote="A different quote"),
    _row(_SECOND, "temporary_uploads/paper.md", 1, local_evidence_excerpt=_SECOND),
])
def test_unsupported_or_unready_chunks_cannot_grant_an_exact_measurement(run, row):
    assert not run([row], "How large is the limit in Eq. (14b)?")["hits"]


def test_ordinary_search_no_full_scan_no_implicit_scope_and_no_model_override(run):
    chunks = [_row(_SECOND)]
    index = BM25Retriever(chunks)
    assert "numbered_estimates" not in vars(index)
    assert list(index.numbered_estimates) == ["14b"]
    assert index.numbered_estimates is index.numbered_estimates
    for q in ("See 14b", "Equation (14)", "Formula 14b2", "Equation (14b) and Table 4",
              'In the paper "Other work", explain Eq. (14b).'):
        assert not run(chunks, q)["hits"]
    for args in (dict(aliases=["synonym"]), dict(exact=True), dict(model=True)):
        assert not run(chunks, "Equation (14b)", **args)["hits"]


def _images(*tags, source="A.md"):
    from kb.chunking import chunk_markdown
    from kb.equation_images import PrintedEquation

    pictures = [PrintedEquation(7, tag, f"page_7_eq_{i}.png").markdown() for i, tag in enumerate(tags, 1)]
    return chunk_markdown("\n\n".join(["<!-- kb_page: 7 -->", *pictures]), source)


def test_image_locations_have_no_citable_text_and_are_not_general_search_results(run, tmp_path):
    chunks = _images("A.2", "2", "2a")
    assert len(chunks) == 3
    q = "Where is Equation (A.2)?"
    hits = run(chunks, q)["hits"]
    hit, = hits
    assert hit["meta"]["equation_tag"] == "A.2" and hit["meta"]["asset_name"] == "page_7_eq_1.png"
    assert hit["meta"]["cite_policy"] == "locate_only"
    assert hit["meta"]["evidence_status"] == "image_only"
    assert not hit["meta"].get("local_numbered_estimate")
    assert not tools._extract_readable_evidence_sentence(hit)
    _, confidence = _prepare_scoped_evidence(q, hits, {}, {"query_scope": "current_paper"}, tmp_path, None)
    answer = tools._fallback_grounded_answer(q, confidence["usable_hits"])
    assert "Equation (A.2)" in answer and "page 7" in answer and "source image" in answer
    assert "[1]" not in answer and ".png" not in answer and "is preserved" not in answer
    assert not run(chunks, "Equation (2b)")["hits"]
    assert not run(chunks, "Equation (A.2) on page 8")["hits"]
    assert not run(chunks, q, model=True)["hits"]
    assert not run(chunks, q, aliases=["A.2"])["hits"]
    assert not run(chunks, q, sources=["A.md"], selection=[
        dict(sourcePath="A.md", excerpt=chunks[1]["text"], kind="reader_selection")
    ])["hits"]


def test_locator_is_never_concatenated_to_author_prose_or_added_to_overlapping_text():
    from kb.chunking import chunk_markdown
    from kb.equation_images import PrintedEquation

    item = PrintedEquation(4, "23", "page_4_eq_2.png")
    md = "\n\n".join(["<!-- kb_page: 4 -->", "Before the display.", item.markdown(), "After the display."])
    chunks = chunk_markdown(md, "A.md")
    assert [c["text"] for c in chunks] == ["Before the display.", item.locator(), "After the display."]
    index = BM25Retriever(chunks)
    assert list(index.numbered_estimates) == ["23"]
    results = index.search("preserved as a source image on page 4", top_k=4)
    assert not any(item.locator() in h["text"] for h in results)


@pytest.mark.parametrize("field,value", [
    ("page_start", 6), ("page_end", True), ("equation_assets", ["page_9_eq_1.png"]),
    ("equation_assets", ["../page_7_eq_1.png"]), ("equation_numbers", [8]),
    ("printed_equation_tag", "11"), ("conversion_fallback_kinds", []), ("evidence_ready", False),
])
def test_mismatched_locator_cannot_bind_an_equation(run, field, value):
    chunks = _images("12")
    chunks[0]["meta"][field] = value
    assert not run(chunks, "Equation (12)")["hits"]


def test_image_and_measurement_same_number_keep_separate_roles(run):
    rows = [_row(_SECOND), *_images("14b", source="B.md")]
    q = "公式（14b）的测量结果是什么？"
    hits = run(rows, q)["hits"]
    answer = tools._fallback_grounded_answer(q, hits)
    assert "不同文献" in answer and "第 7 页" in answer and "原图" in answer and _SECOND in answer
    assert "[1]" in answer and "[2]" not in answer
    selected, = run(rows, q, sources=["B.md"])["hits"]
    assert selected["meta"]["source_path"] == "B.md"


def test_printed_locations_never_become_literal_or_semantic_evidence():
    from kb.source_scoped_dense_retriever import SourceScopedDenseRetriever, TextDenseRetriever
    from kb.evidence_precision import cited_passage
    from kb.evidence_source_focus import PaperPostings
    from kb.parent_collapsed_dense_retriever import ParentCollapsedDenseRetriever

    image, = _images("14b")
    image["id"] = "equation"
    body = dict(id="paragraph", text="A measurement on the same page.", meta={"source_path": "A.md"})
    rows = [image, body]
    vectors = [(1.0, 0.0), (0.6, 0.8)]

    def embed(_):
        return 1.0, 0.0

    scoped = SourceScopedDenseRetriever(rows, vectors, embed)
    for index in (TextDenseRetriever(rows, vectors, embed), scoped,
                  ParentCollapsedDenseRetriever(rows, parent_embeddings=vectors,
                                                child_embeddings={"equation": [(0, vectors[0])]}, embed_query=embed)):
        assert [h["id"] for h in index.search("The measurement", top_k=2)] == ["paragraph"]
    for mode in ("The measurement", "Equation on page 7"):
        result = scoped.search_scoped(mode, source_paths=["A.md"], top_k=2)
        assert [h["id"] for h in result] == ["paragraph"]
    assert list(PaperPostings(rows).rows.values()) == [(1,)]
    assert cited_passage(image) == ""
    assert cited_passage({**image, "meta": {**image["meta"], "citation_plan_evidence_quote": "invented"}}) == ""
    assert cited_passage(body) == body["text"]
