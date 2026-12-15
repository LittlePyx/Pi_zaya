"""An independent question may use a scarce slot only inside the same paper."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from kb.agent import runner
from kb.agent.local_passage import local_method_statement, prepare_local_passages
from kb.evidence_method_balance import balance_methods
from kb.evidence_method_statements import asks_sample_count, declared_roles, requested_role, sample_count
from kb.evidence_methods import method_requests
from kb.evidence_questions import question_parts
from kb.retriever_cache import clear_retriever_cache
from kb.store import save_docs_index, write_doc_chunks

_Q = "What model was used? How large was the dataset?"
_ZH = "采用了哪种模型？样本量有多大？"
_SAMPLE = "We obtained 8,240 annotated observations for model training."
_MODEL = "Our group uses the Glacier model for all predictions."


def _row(i, text):
    return {"id": str(i), "text": text, "score": 0.05, "meta": {
        "chunk_id": str(i), "source_path": "Orchid.md", "page_start": i + 1, "page_end": i + 1,
        "evidence_ready": True,
    }}


def _rows():
    return [_row(i, text) for i, text in enumerate([
        "The dataset covers two model families.",
        *(f"The model used a batch size of {64*i} and a filter size of {2*i+1} on this dataset." for i in range(1, 7)),
        _SAMPLE, _MODEL, "Each batch contains 128 samples from this dataset.",
    ])]


def _rank(query, rows, limit=6):
    return balance_methods(question_parts(query), method_requests(query), rows, list(range(len(rows))), limit)


@pytest.mark.parametrize("query", [_Q, _ZH, "本文使用了哪种模型？这个数据集规模多大？"])
def test_current_paper_search_keeps_model_and_count_with_independent_page_targets(query, tmp_path):
    rows = _rows()
    before = deepcopy(rows)
    ranks = _rank(query, rows)
    assert ranks[0] == 0 and {7, 8} <= set(ranks[:4])
    assert rows == before and sorted(ranks) == list(range(len(rows)))
    write_doc_chunks(tmp_path, "Orchid", rows)
    save_docs_index(tmp_path, {"Orchid": {"num_chunks": len(rows), "index_status": "ready"}})
    try:
        result = runner.run_research_agent(
            query, db_dir=tmp_path, settings=None, top_k=6, external_supplement_mode="disabled",
            query_scope="current_paper", current_source_path="Orchid.md",
        )
    finally:
        clear_retriever_cache()
    assert len(result["hits"]) <= 6 and result["answer"].count("\n- ") <= 4
    for page, quote in [(8, _SAMPLE), (9, _MODEL)]:
        slot = next(i for i, row in enumerate(result["hits"], 1) if row["text"] == quote)
        meta = result["hits"][slot - 1]["meta"]
        assert meta["page_start"] == meta["page_end"] == page
        assert meta["local_evidence_excerpt"] == quote
        assert any(quote.rstrip(".") in line and f"[{slot}]" in line for line in result["answer"].splitlines())


@pytest.mark.parametrize("body", [
    "Our batch size was 1024 with a 32 by 32 filter.",
    "Each mini-batch includes 64 images.",
    "We used 48 samples per batch.",
    "We collected 50 observations for each class.",
    "The model has 16 layers and 24 attention heads.",
    "Table 20 lists the sample names in the 2020 study.",
    "每批包含128个样本。",
    "卷积核尺寸为 3，批量为 512。",
])
def test_model_settings_and_references_do_not_imply_collection_size(body):
    assert not sample_count(body)
    assert "sample_count" not in declared_roles(body)


@pytest.mark.parametrize("query", [
    "What is the batch size for this dataset?", "How many datasets were used?",
    "How many labels are present in the data?", "有几个数据集？", "数据集的图像尺寸是多少？",
])
def test_counts_of_datasets_and_attributes_are_not_sample_sizes(query):
    assert not asks_sample_count(query)


def test_count_and_attribution_are_separate_checks():
    assert sample_count("The cohort size was 842.")
    assert sample_count("The experiment included 300 unlabeled dialogues.")
    text = "我们共收集了12,230条数据。本文使用 Glacier 模型训练。"
    assert sample_count(text)
    assert declared_roles(text) == {"model", "sample_count"}
    for paragraph in ["Another team collected 500 samples.", "If we used the Glacier model, this could work.",
                      "We plan to use the Glacier model.", "We collected samples. 500 samples were discarded.",
                      "We obtained 620. Images were checked separately."]:
        assert not declared_roles(paragraph)
    for prompt in ["How large was the Kestrel dataset?", "How large was the model?", "Which model was used for testing?",
                   "Aster使用了什么模型？", "测试集有多少个样本？", "How many patients were excluded?"]:
        assert not requested_role(question_parts(prompt + " What was the control?")[0])


def test_statement_requires_a_single_visible_original_sentence_and_positive_scoped_hit():
    row = _row(7, _SAMPLE)
    row["meta"]["local_evidence_excerpt"] = _SAMPLE
    def accepted(hit, scope="current_paper", local=True):
        return runner._assess_retrieval_confidence(
            _ZH, [hit], scope_context={"query_scope": scope}, local_passages=local,
        )["usable_hits"]

    assert local_method_statement(_ZH, row) == "sample_count"
    assert accepted(row) == [row]
    assert not accepted(row, local=False) and not accepted(dict(row, score=0))
    assert not accepted(row, scope="basket") and not accepted(row, scope="library")
    for extra in ({"page_end": 9}, {"local_phrase_match": True}, {"structured_kind": "table_row"},
                  {"evidence_ready": False}, {"local_companion_of": 1}, {"excerpt_left_clipped": True},
                  {"local_excerpt_joined": True}, {"citation_plan_evidence_quote": _SAMPLE},
                  {"local_evidence_excerpt": _MODEL}):
        assert not accepted(dict(row, meta={**row["meta"], **extra}))
    assert not accepted(dict(row, text="Suppose " + _SAMPLE))
    assert not accepted(dict(row, text="If we had fewer observations."))
    assert not local_method_statement("这批儿童的样本量有多大？采用了哪种模型？", row)


def test_whole_sentence_selection_uses_the_declared_count_instead_of_batch_parameters():
    text = "The sample dataset was studied with a batch size of 512 in the training model. " + _SAMPLE
    for query in (_Q, _ZH):
        chosen = prepare_local_passages([_row(3, text)], query, [], [])[0]
        quote = chosen["meta"]["local_evidence_excerpt"]
        assert quote in text and _SAMPLE in quote


def test_stable_head_and_tail_and_no_cross_source_or_fixed_quote_swaps():
    rows = _rows() + [_row(i, "The dataset covers several models.") for i in range(10, 62)]
    original = deepcopy(rows)
    ranks = _rank(_Q, rows)
    assert ranks[0] == 0 and ranks[48:] == list(range(48, 62))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(result == ranks for result in pool.map(lambda _: _rank(_Q, rows), range(12)))
    assert rows == original
    order = list(range(len(rows)))
    assert _rank(_Q, rows, 3) == _rank("How large was the dataset?", rows) == order
    for extra in ({"source_path": "Other.md"}, {"source_path": ""}, {"local_phrase_match": True},
                  {"evidence_ready": False}, {"structured_kind": "table_row"}, {"citation_plan_evidence_quote": _MODEL}):
        altered = deepcopy(rows)
        altered[4]["meta"].update(extra)
        assert _rank(_Q, altered) == order
