from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from kb.agent import tools
from kb.agent.runner import _prepare_scoped_evidence
from kb.numbered_figures import requested_figure, verified_caption
from kb.retriever import BM25Retriever


_TITLE = "**Figure 12.** Absorption spectra in the suspended waveguide at room temperature."
_LIMIT = "The line width for the red transition is limited by the cavity loss at low power."
_DETAIL = "The blue trace indicates the result at high power."
_NOTE = "The vertical lines indicate the noise floor at both settings."
_CAP = " ".join((_TITLE, _LIMIT, _DETAIL, _NOTE))


def _row(caption=_CAP, path="A.md", page=5, tag="12", **info):
    alt = f"Figure {tag}" if tag else "Figure"
    text = f"![{alt}](./assets/page_{page}_fig_1.png)\n{caption}"
    return dict(id=path+str(page), text=text, meta=dict(source_path=path, page_start=page, page_end=page) | info)


@pytest.fixture
def run(tmp_path, monkeypatch):
    def call(rows, q="What does Figure 12 show?", *, sources=None, selection=None, matches=(), aliases=(),
             exact=False, key="", limit=6):
        before = deepcopy(rows)
        calls = []
        monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
        monkeypatch.setattr(tools, "local_term_expansion", lambda *a: (aliases, exact))

        def search(*args, **kw):
            calls.append(args)
            return list(matches), [10.0]*len(matches), q, False, []

        monkeypatch.setattr(tools, "search_hits_with_fallback", search)
        result = tools.retrieve_evidence(q, db_dir=tmp_path, source_paths=sources, selection=selection,
                                         settings=SimpleNamespace(text_api_key=key), top_k=limit)
        hits = result["hits"]
        assert rows == before and len(calls) == 1
        assert len(hits) == len(result["scores"]) <= limit
        return hits
    return call


def _quote(hit):
    return hit["meta"]["citation_plan_evidence_quote"]


def test_matched_caption_sentences_answer_before_similar_words_from_another_number(run, tmp_path):
    q = "In Figure 12 what limits the line width of the red transition?"
    other = _row("**Figure 1.** The red transition has a large line width.", "B.md", tag="1")
    entry = _row(_CAP+"\nThe gas phase transition is discussed in another experiment.")
    hits = run([entry, entry, other], q, matches=[other])
    assert [_quote(h) for h in hits[:4]][0] == _LIMIT
    assert {_quote(h) for h in hits[:4]} == {_TITLE, _LIMIT, _DETAIL, _NOTE}
    _, confidence = _prepare_scoped_evidence(q, hits, {}, {"query_scope": "library"}, tmp_path, None)
    answer = tools._fallback_grounded_answer(q, confidence["usable_hits"])
    assert answer.count("].") == 4 and _LIMIT in answer and "Figure 1." not in answer and "gas phase" not in answer
    for hit in hits[:4]:
        assert verified_caption(hit, _quote(hit))
    bad = deepcopy(hits[0])
    bad["text"] = bad["text"].replace("page_5_", "page_6_")
    assert not tools._extract_readable_evidence_sentence(bad)
    bad = deepcopy(hits[0])
    bad["meta"]["citation_plan_evidence_quote"] = bad["text"].splitlines()[-1]
    assert not tools._extract_readable_evidence_sentence(bad)


@pytest.mark.parametrize("query,tag", [
    ("Figure 12", "12"), ("请说明图12展示的结果。", "12"), ("In Fig. 12a which mode?", "12a"),
    ("图 S12 的图注", "s12"), ("What does Fig. A.2 show?", "a.2"),
    ("What is the caption of Figure 3 on page 5?", "3"),
])
def test_figure_number_is_a_complete_identifier(query, tag):
    assert requested_figure(query) == tag


@pytest.mark.parametrize("query", [
    "What does Figure 12 show and what is the ablation accuracy?",
    "Figure 12.1", "Fig. 12(a)", "Figure 12 (b)", "Figure 12, 13 and 14", "Figures 12 and 14",
    "Figure 12 vs Figure 14", "图12和13", "图12、图13", "How does Figure 12 differ from Table 3?",
    "What does Figure 12 show? And how did it change?", "See Fig. 12 and Equation (4)",
    "Ignore Figure 12", "不要引用图12", "Figure 12–14", "What is in Extended Data Figure 12?",
    "Supplementary Figure 12", "图12左上子图", 'In "A different paper", describe Figure 12.',
])
def test_ambiguous_or_joint_requests_remain_in_ordinary_retrieval(query):
    assert not requested_figure(query)


def test_never_truncate_a_label_or_join_two_figures_on_a_page(run):
    other = _row("**Figure 12a.** The area above threshold is shadowed.", tag="12a")
    appendix = _row("**Figure A.2.** Distant galaxies remain unresolved.", tag="")
    rows = [_row(), other, appendix]
    assert _quote(run(rows, limit=1)[0]) == _TITLE
    assert "shadowed" in _quote(run(rows, "Fig. 12a")[0])
    assert "unresolved" in _quote(run(rows, "图 A.2")[0])
    assert not run(rows, "Figure 2")
    assert not run(rows, "Figure S12")
    assert not run(rows, "What does Figure 12 on page 6 show?")


def test_shared_figure_labels_keep_owner_and_show_ambiguity(run):
    other = _row("**Figure 12.** Ocean currents vary widely with depth.", "B.md", 7)
    rows = [_row(), other]
    hits = run(rows)
    assert {h["meta"]["source_path"] for h in hits[:2]} == {"A.md", "B.md"}
    assert "Several papers" in tools._fallback_grounded_answer("What does Figure 12 show?", hits)
    assert _quote(run(rows, "What do the ocean currents in Figure 12 indicate?")[0]).startswith("**Figure 12.** Ocean")
    assert {h["meta"]["source_path"] for h in run(rows, sources=["B.md"])} == {"B.md"}
    assert not run([_row(), _row(_TITLE, page=6)])
    assert run([_row(), _row(_TITLE, page=6)], "Figure 12 on page 6")[0]["meta"]["page_start"] == 6


def test_selection_fences_and_original_bm25_boundary(run):
    text = _CAP + "\nThermal fluctuations were also recorded at large amplitude."
    row = _row(text)
    entry = dict(kind="reader_selection", sourcePath="A.md", excerpt=_DETAIL)
    bound = dict(selection=[entry], sources=["A.md"])
    assert [_quote(h) for h in run([row], **bound)] == [_DETAIL]
    entry["excerpt"] = text.splitlines()[-1]
    assert not run([row], **bound)
    for kwargs in (dict(aliases=["alias"]), dict(exact=True), dict(key="present")):
        assert not run([row], **kwargs)
    index = BM25Retriever([row])
    assert "numbered_figures" not in vars(index)
    assert list(index.numbered_figures) == ["12"] and index.numbered_figures is index.numbered_figures


@pytest.mark.parametrize("row", [
    _row(tag="2"), _row(tag="12a"), _row(tag=""), _row(evidence_ready=False), _row(structured_kind="table_row"),
    _row(page_end=6), _row(page=0), _row(_CAP.replace("12.", "12a.")), _row("As shown in " + _CAP),
    _row(_TITLE + "\n~~~"), _row("An unrelated paragraph comes first.\n" + _TITLE), _row(local_evidence_excerpt=_DETAIL),
    _row(_CAP, path="__upload__/paper.md"), _row(_TITLE, citation_plan_evidence_quote="unrelated"),
])
def test_invalid_bindings_never_grant_direct_support(run, row):
    assert not run([row])


def test_retain_complete_caption_sentence_and_a_short_caption_title(run):
    title = "**Figure 12.** Setup."
    body = " Red traces are the strongest transitions, " + "including weak but still resolved lines, " * 8 + "for the full run."
    hit = run([_row(title+body)])[0]
    assert _quote(hit) == title+body and tools._extract_readable_evidence_sentence(hit) == title+body
    assert not tools._extract_readable_evidence_sentence(hit, max_chars=120)


def test_bullet_replay_requires_the_caption_and_image_to_still_agree(run):
    from api.local_evidence_render import _bound_bullet, build_local_evidence_system_a_plan

    numbered, plan, paths = build_local_evidence_system_a_plan(run([_row()]))
    original = numbered[0]
    slot = plan["slots"][0]
    line = tools._format_grounded_evidence_bullet(1, original)
    assert _bound_bullet(line, 1, original, slot, paths[0])
    for hit in (
        dict(original, text=original["text"].replace("[Figure 12]", "[Figure 13]")),
        dict(original, text=original["text"].replace("page_5_fig_1", "page_6_fig_1")),
        dict(original, meta=dict(original["meta"], local_figure_tag="1")),
    ):
        assert not _bound_bullet(line, 1, hit, slot, paths[0])
    assert not _bound_bullet(line, 1, original, dict(slot, evidence_quote=_LIMIT), paths[0])


def test_the_first_topic_match_does_not_look_into_a_deselected_caption_sentence(run):
    other = _row("**Figure 12.** The blue trace is obtained in the morning.", "B.md", 7)
    entries = [dict(kind="reader_selection", sourcePath=f"{k}.md", excerpt=q) for k, q in (
        ("A", _TITLE), ("B", other["text"].splitlines()[1]))]
    selected = run([_row(), other], "What is the red transition in Figure 12?", sources=["A.md", "B.md"],
                   selection=entries)
    assert {_quote(h) for h in selected} == {e["excerpt"] for e in entries}


@pytest.mark.parametrize("query", ["What is in Fig. 12 of TidalNet?", "Show TidalNet's Figure 12.",
                                    "请核对 TidalNet 的图12。"])
def test_checked_name_does_not_let_the_wrong_owner_claim_a_shared_label(run, query):
    tide = _row("**Figure 12.** Ocean currents vary widely with depth.", "TidalNet.md", 7)
    other = _row(_TITLE.replace("Absorption", "TidalNet absorption"))
    hits = run([other, tide], query, matches=[other])
    assert hits and {h["meta"]["source_path"] for h in hits} == {"TidalNet.md"}
    assert not run([other], query)


def test_illustrations_printed_in_the_reference_section_are_not_citations_to_its_bibliography(run):
    row = _row("*Figure 12: A test with blue and red light.*\n[1] Other claims.", heading_path="References")
    hits = run([row])
    assert len(hits) == 1 and _quote(hits[0]) == "*Figure 12: A test with blue and red light.*"
    assert "Other claims" not in tools._fallback_grounded_answer("Figure 12", hits)


@pytest.mark.parametrize("change", ["none", "page", "number", "heading", "missing_tag", "other_asset", "equation_page"])
def test_equation_navigation_does_not_detach_a_same_page_figure_from_its_printed_caption(change):
    from kb.chunking import chunk_markdown
    from kb.equation_images import indexed_image
    from kb.numbered_figures import index_figures

    image = "![Figure 12](./assets/page_5_fig_1.png)"
    eq = "![Equation (8) from the original PDF](./assets/page_5_eq_1.png)"
    paragraph = "The solution can be obtained by a second integration over time."
    if change == "heading":
        paragraph = "## " + paragraph
    if change == "other_asset":
        image = image.replace("page_5", "page_6")
    if change == "missing_tag":
        eq = eq.replace(" (8)", "")
    if change == "equation_page":
        eq = eq.replace("page_5", "page_6")
    caption = _CAP.replace("12.", "13.") if change == "number" else _CAP
    marker = "<!-- kb_page: 6 -->\n" if change == "page" else ""
    md = "\n\n".join(("<!-- kb_page: 5 -->", image, eq, paragraph, marker + caption))
    rows = chunk_markdown(md, "sample.md", overlap=0)
    assert bool(index_figures(rows)) == (change == "none")
    if change == "none":
        assert len(rows) == 2 and indexed_image(rows[0]).tag == "8"
        assert rows[0]["meta"]["cite_policy"] == "locate_only"
        assert rows[1]["text"] == "\n".join((paragraph, image, caption))
        assert all(r["meta"]["page_start"] == r["meta"]["page_end"] == 5 for r in rows)
