from __future__ import annotations

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

import pytest

from kb.agent import tools
from kb.retriever import BM25Retriever

_TITLE = "Polar Currents in a Narrow Channel"
_QUESTION = "Where was the station located? What was the sampling interval?"
_PROMPT = f'In the paper "{_TITLE}", {_QUESTION}'


def _row(source, text, n=1, **metadata):
    return {"id": str(n), "text": text,
            "meta": {"source_path": source + ".md", "chunk_id": str(n), **metadata}}


@pytest.mark.parametrize("title", [f'In the paper "{_TITLE}", ', f'From “{_TITLE}”: ',
                                   f"在《{_TITLE}》中，", f"根据论文《{_TITLE}》，"])
def test_explicit_title_separates_the_topic_from_the_paper(title):
    source = [_row("field", "We measured the interval at several stations.", title=_TITLE),
              _row("field", "Our sampling interval was four minutes.", 2)]
    refs = [_row(f"receiver{i}", f"Our sampling interval was shorter than in {_TITLE}.") for i in range(20)]
    index = BM25Retriever([*refs, *source, _row("field", "Sampling was daily.", 3, evidence_ready=False),
                           _row("_tmp_upload", f"# {_TITLE}\nOur interval was 1 ms.")])
    assert index.named_paper(title + _QUESTION) == (source, _QUESTION)
    assert index.named_paper(title.lower().replace("narrow", "narrow   ") + _QUESTION) == (source, _QUESTION)


@pytest.mark.parametrize("query", [
    _QUESTION, "What does the term " + _TITLE + " mean?", f'In the paper "{_TITLE}"',
    _PROMPT + " Compare with another study.", _PROMPT + " Compare with 《南极数据汇编》.",
    _PROMPT + " Compare this study with the earlier surveys.",
    'In the paper "Polar Currents", what happened?', _PROMPT + " " * 1600,
])
def test_do_not_infer_a_filter_from_a_mention_another_requested_source_or_incomplete_title(query):
    index = BM25Retriever([_row("a", f"# {_TITLE}\nSampling at sea.")])
    assert index.named_paper(query) is None


def test_ambiguous_titles_are_local_to_each_index_and_never_accumulate_per_query_state():
    a = _row("coast/site", f"# {_TITLE}\nField observations.")
    b = _row("inland/site", "Different observations.", paper_title=_TITLE)
    c = _row("plain/other", "References to " + _TITLE)
    duplicate, single = BM25Retriever([a, b, c]), BM25Retriever([a, c])
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda db: db.named_paper(_PROMPT), [duplicate, single] * 8)) == [
            None, ([a], _QUESTION),
        ] * 8
    assert single.named_paper(_QUESTION) is None
    rows, _ = single.named_paper(_PROMPT)
    rows[0]["meta"]["edited"] = True
    assert "edited" not in single.named_paper(_PROMPT)[0][0]["meta"]


def test_the_agent_uses_the_named_source_without_mutating_or_overriding_a_basket(tmp_path, monkeypatch):
    rows = [_row("coast", "The sampling interval was four minutes.", doc_title=_TITLE),
            _row("inland", "The sampling interval was two days.")]
    before = deepcopy(rows)
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    for selected, expected in ((None, "coast.md"), (["inland.md"], "inland.md")):
        result = tools.retrieve_evidence(_PROMPT, db_dir=tmp_path, source_paths=selected)
        assert {hit["meta"]["source_path"] for hit in result["hits"]} == {expected}
    assert rows == before


@pytest.mark.parametrize("title", ['"Polar" Channels at Dawn', 'One "Polar" Channel'])
def test_balanced_inner_quotes_belong_to_the_title(title):
    paper = _row("field", "Observations ran from May to August.", title=title)
    index = BM25Retriever([paper])
    prompt = f'In the paper "{title}", {_QUESTION}'
    assert index.named_paper(prompt) == ([paper], _QUESTION)
    assert index.named_paper(prompt + " Compare it with another paper.") is None
    assert index.named_paper('In the paper "", Which model?') is None
    assert index.named_paper('In the paper "One "Polar Channel", How long?') is None


def test_resolved_title_does_not_compete_with_the_question_when_extracting_or_showing(tmp_path, monkeypatch):
    from kb.agent import runner

    source = _row("field", "Polar Currents in a Narrow Channel motivated the study. "
                  "We located the station on the southern shore. The sampling interval was four minutes.",
                  title=_TITLE)
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: [source])
    original, prepared, rendered = runner.prepare_local_passages, [], []
    fallback = tools._fallback_passages

    def prepare(hits, prompt, *args, **kwargs):
        prepared.append(prompt)
        return original(hits, prompt, *args, **kwargs)

    def select(prompt, hits, limit):
        rendered.append(prompt)
        return fallback(prompt, hits, limit)

    monkeypatch.setattr(runner, "prepare_local_passages", prepare)
    monkeypatch.setattr(tools, "_fallback_passages", select)
    answer = runner.run_research_agent(_PROMPT, db_dir=tmp_path, query_scope="library",
                                       external_supplement_mode="disabled", settings=None)
    assert prepared == rendered == [_QUESTION]
    assert answer["agent_trace"]["status"] == "done" and "four minutes" in answer["answer"]
    assert "title_resolved" not in tools.retrieve_evidence(_PROMPT, db_dir=tmp_path, source_paths=["field.md"])


@pytest.mark.parametrize("query, notice", [
    (f'In the paper "{_TITLE}", density?', "found the paper by title"),
    (f'根据论文《{_TITLE}》，密度如何？', "已按题名找到这篇论文"),
])
def test_title_match_without_passages_does_not_borrow_another_paper(tmp_path, monkeypatch, query, notice):
    from kb.agent import runner

    rows = [_row("coast", "Las mediciones se realizaron en cuatro minutos.", title=_TITLE),
            _row("other", "We measured density. 密度如何？")]
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    result = runner.run_research_agent(query, db_dir=tmp_path, query_scope="library",
                                       external_supplement_mode="disabled", settings=None)
    assert not result["hits"] and notice in result["answer"]
    assert notice not in tools._fallback_grounded_answer(query, [])
    for reason in ("only_bibliography", "unverified_table_row", "no_glossary_passage"):
        notes = {"title_resolved": True, "evidence_gate": {"reasons": [reason]}}
        assert notice not in tools._fallback_grounded_answer(query, [], agent_notes=notes)
