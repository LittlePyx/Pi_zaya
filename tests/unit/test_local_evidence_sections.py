from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from kb.agent import runner, tools
from kb.agent.evidence_sections import asks_for_entries, body_positions

_QUERY = "What did the authors report for detector drift? Give supporting citations."
_REFERENCE = "D. Example, The first measurements of detector drift. Journal of Tests 28 (2001)."
_BODY = "The authors measured detector drift of 2.75 percent using a thermal reference."


def _row(i, text=_BODY, heading="Methods", source="p.md"):
    return {"text": text, "score": 11.0 - i, "meta": {
        "source_path": source, "page_start": i, "page_end": i, "chunk_id": f"chunk-{i}",
        "heading_path": heading, "local_evidence_excerpt": text,
    }}


def _ref(i=1, **kw):
    return _row(i, _REFERENCE, heading="Main / References", **kw)


@pytest.mark.parametrize("prompt", [
    "Who is cited for drift?", "Which works are cited in this study?", "List the studies cited by the authors.",
    "Which publications does the paper cite?", "What are the cited works?", "Look up reference 6",
    "Show the references", "References", "View the reference list", "What is the DOI of the cited paper?",
    "Find the paper in the bibliography", "DOI 10.0001/article", "Works cited", "列出本文的参考文献",
    "请打开参考文献章节", "参考文献中有哪些题录？", "文中引用了哪些论文？", "文献 [3] 是什么？",
    "参考文献 32", "补充材料参考文献的题名是什么？",
])
def test_explicit_entry_queries_can_still_find_and_cite_the_original_entry(prompt):
    assert asks_for_entries(prompt)
    assert body_positions(prompt, [_ref()]) == [0]
    assert "[1]" in tools._fallback_grounded_answer(prompt, [_ref()])


@pytest.mark.parametrize("prompt", [
    _QUERY, "What is the reference dataset?", "Which reference dataset did the authors use?",
    "What is the frequency, give references.", "What were the results? Please cite and give supporting references.",
    "What did the authors do? Don't list the references.", "Please attach citations.",
    "Use a reference measurement to compute the drift.", "请给出对应引用", "作者采用了什么处理？给出支持证据。",
    "不要列出参考文献，只给出传感器数值", "给每个结论附上引用", "请比较参考值，注明来源。",
])
def test_requesting_support_does_not_turn_a_listed_title_into_an_experimental_result(prompt):
    assert not asks_for_entries(prompt)
    assert body_positions(prompt, [_ref(), _row(2)]) == [1]


@pytest.mark.parametrize("heading", [
    "References", "VIII. REFERENCES", "Supplementary References", "Chapter / 8 Bibliography",
    "Works cited", "Methods / 参考文献", "References and notes", "Abstract/References",
])
def test_exact_leaf_only_and_no_changes_to_claims_with_inline_citations(heading):
    rows = [_row(1, heading=heading), _row(2, _BODY + " [1]", heading=heading + " / Supplementary Methods"),
            _row(3, heading="Reference Measurements"), _row(4, heading="References to earlier datasets")]
    assert body_positions(_QUERY, rows) == [1, 2, 3]


@pytest.mark.parametrize("respond", [tools._fallback_grounded_answer, tools._fallback_quality_gate_answer])
def test_saved_numbers_do_not_shift_and_missing_slot_is_filled_with_available_body(respond):
    hits = [_row(1), _ref(2), _row(3, "Tests used a reference thermocouple throughout the experiment."),
            _row(4, "We validated the measurements against three calibration runs."),
            _row(5, "An independent detector was held at a constant temperature.")]
    original = deepcopy(hits)
    answer = respond(_QUERY, hits)
    assert "[2]" not in answer and "Journal of Tests" not in answer
    assert all(f"[{i}]" in answer for i in [1, 3, 4, 5])
    assert hits == original
    assert "Only bibliography entries" in respond(_QUERY, [_ref()])
    assert "只检出参考文献" in respond("测量误差是多少？", [_ref()])


def _search(monkeypatch, rows):
    def search(query, retriever, limit, settings, **kwargs):
        return rows, [hit["score"] for hit in rows], query, False, []
    monkeypatch.setattr(tools, "load_all_chunks", lambda *a, **kw: rows)
    monkeypatch.setattr(tools, "search_hits_with_fallback", search)


@pytest.mark.parametrize("paths", [None, ["p.md"]])
def test_remove_before_limiting_and_keep_aligned_scores(monkeypatch, tmp_path, paths):
    refs = [_ref(), _row(2), _row(3, "Other results appear in the supplement.")]
    _search(monkeypatch, refs)
    args = dict(db_dir=tmp_path, source_paths=paths, top_k=2)
    result = tools.retrieve_evidence(_QUERY, **args)
    assert result["hits"] == refs[1:] and result["scores"] == [9, 8]
    assert tools.retrieve_evidence("List the references", **args)["hits"] == refs[:2]
    online = tools.retrieve_evidence(_QUERY, settings=SimpleNamespace(text_api_key="configured"), **args)
    assert online["hits"] == refs[:2]


def test_basket_uses_remaining_rows_without_a_new_probe_or_escaping_scope(monkeypatch, tmp_path):
    rows = [_ref(), _ref(2, source="b.md"), _row(3, source="b.md"), _row(4, source="c.md")]
    def no_search(*args, **kwargs):
        pytest.fail("The original result contained both selected sources")
    monkeypatch.setattr(tools, "search_hits_with_fallback", no_search)
    result = tools._balanced_scoped_hits([rows[:1], rows[1:3]], rows, query=_QUERY, top_k=2,
                                        lookup_terms=[], db_dir=tmp_path, local_passages=True)
    assert result == [rows[2]]


def test_only_entries_get_an_explanation_without_any_citation(monkeypatch, tmp_path):
    _search(monkeypatch, [_ref()])
    result = tools.retrieve_evidence(_QUERY, db_dir=tmp_path)
    assert result.get("only_bibliography") and result["hits"] == result["scores"] == []
    scoped, confidence = runner._prepare_scoped_evidence(_QUERY, [], result, {"query_scope": "library"}, tmp_path, None)
    gate = runner._pre_generation_evidence_gate(scoped, query=_QUERY, scope_context={"query_scope": "library"},
                                                retrieval_confidence=confidence)
    body = tools._fallback_grounded_answer(_QUERY, [], agent_notes={"evidence_gate": gate})
    assert "Only bibliography entries" in body and "[1]" not in body


_TITLE = "Direct Measurements of Detector Drift"
_MARK = "arXiv:2201.00011v3 [physics.optics] 28 Nov 2022"


def _cover(extra=""):
    return _row(1, f"# {_TITLE}\n{extra}{_MARK}", heading=_TITLE)


@pytest.mark.parametrize("extra", ["", "$$\nEmma Allen∗ An Leung†\n$$\n", "René Voss∗\n"])
def test_front_page_without_prose_does_not_occupy_a_body_answer_position(extra):
    hits = [_cover(extra), _row(2), _row(3, "The lab confirmed the drift over a 30 day period.")]
    assert body_positions(_QUERY, hits) == [1, 2]
    assert body_positions("作者如何测量探测器的漂移？", hits) == [1, 2]
    assert body_positions(_QUERY, hits[:1]) == [0]
    assert body_positions(_QUERY, hits, exact=True) == [0, 1, 2]
    assert body_positions(_QUERY, [hits[0], _ref(), _row(2, source="other.md")]) == [0, 2]
    text = tools._fallback_grounded_answer(_QUERY, hits)
    assert "[2]" in text and "[1]" not in text and _MARK not in text


@pytest.mark.parametrize("prompt", [
    "What is the title?", "Who are the authors?", "该文章的作者是谁？", "Which arXiv ID?", "何时发表？",
    "Who wrote this paper?", "Emma Allen", "Is this a preprint?", "List the references",
])
def test_metadata_or_name_lookups_keep_title_blocks(prompt):
    assert body_positions(prompt, [_cover("Emma Allen∗\n"), _row(2)]) == [0, 1]


@pytest.mark.parametrize("extra", [
    "The experiment lasted 12 days.\n", "$$\nA = b ∗ c\n$$\n", "## Methods\n", "Standard Error\n", "$$\nX Y∗\n$$\n",
])
def test_preserve_first_page_prose_equations_and_labels(extra):
    assert body_positions(_QUERY, [_cover(extra), _row(2)]) == [0, 1]


def test_a_verified_quote_or_a_later_page_is_not_a_front_page_artifact():
    hits = [_cover(), _cover(), _row(2)]
    hits[0]["meta"]["citation_plan_evidence_quote"] = _TITLE
    hits[1]["meta"].update(page_start=3, page_end=3)
    assert body_positions(_QUERY, hits) == [0, 1, 2]
