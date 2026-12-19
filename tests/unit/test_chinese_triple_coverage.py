"""Cross-language evidence must be bound to the question, page and visible sentence."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent import runner
from kb.agent.local_passage import bilingual_overlap
from kb.multi_evidence_retrieval import _fanout_subquestion_hits
from kb.retriever import BM25Retriever
from tools.research_qa.audit_chinese_triples import ORDERS, summarize

QUERY = "用什么优化器和学习率是多少？如何分配训练样本？使用哪些质量指标？"


def _hit(i, text, **meta):
    return {"text": text, "id": str(i), "score": 0.02,
            "meta": {"page_start": i, "page_end": i, "source_path": "study.md", "chunk_id": str(i),
                     "local_evidence_excerpt": text, **meta}}


def test_local_forms_use_one_bounded_probe_per_question(monkeypatch):
    index = BM25Retriever([_hit(1, "Multiple datasets and benchmarks.")])
    probes = []
    monkeypatch.setattr(index, "search", lambda q, top_k: probes.append((q, top_k)) or [])
    _fanout_subquestion_hits("用了哪些数据集？哪些指标衡量质量？训练多少轮数？", index, [], [],
                             top_k=6, db_dir=None, probes_used=[])
    assert [k for q, k in probes] == [12] * 3
    assert "datasets" in probes[0][0] and "metrics" not in probes[0][0]
    assert "metrics" in probes[1][0] and "datasets" not in probes[1][0]
    prompt = "预训练编码器如何判别？数据集有几个场景？"
    assert bilingual_overlap(prompt, _hit(1, "A pre-trained encoder supplies the discriminator.")) == 3
    assert bilingual_overlap(prompt, _hit(1, "A trained encoder supplies the discriminator.")) == 2


def _usable(hit, scope="current_paper"):
    return runner._assess_retrieval_confidence(
        QUERY, [hit], scope_context={"query_scope": scope}, local_passages=True,
    )["usable_hits"]


@pytest.mark.parametrize("text", [
    "We set the optimizer learning rate to 0.002.",
    "The quality metrics are RMSE and MAE.",
])
def test_fused_hits_with_concrete_details_stay_local(text):
    row = _hit(1, text)
    before = deepcopy(row)
    assert _usable(row) == [row] and row == before
    for scope in ("library", "basket"):
        assert not _usable(row, scope)
    assert not _usable(dict(row, score=0))
    for change in ({"page_end": 2}, {"evidence_ready": False}, {"excerpt_right_clipped": True},
                   {"local_table_row": True}, {"local_evidence_excerpt": text + " Extra."}):
        assert not _usable(_hit(1, text, **change))


@pytest.mark.parametrize("text", [
    "We use an optimizer. The learning rate was 0.002.",
    "The optimizer and learning rate are in the appendix.",
    "Quality metrics are in the appendix. RMSE and MAE improved.",
    "The optimizer was compared across 3 learning rate schedules.",
])
def test_no_cross_sentence_or_unrelated_value_admission(text):
    assert not _usable(_hit(1, text))


def test_stability_tracks_goal_identity_even_when_counts_do_not_change():
    rows = {"single": {"shown": [1, 1, 1]}, **{o: {"shown": [1, 1, 0]} for o in ORDERS}}
    rows["321"] = {"shown": [1, 0, 1]}
    totals = summarize({"demo": rows}, "shown")
    assert totals["varying_papers"] == totals["lost_from_single"] == 1
    assert totals["all_orders"] == 12 and not totals["always_complete"]


def test_same_block_can_supply_two_separately_bound_answers():
    from kb.agent.companion_passages import companion_passages

    prompt = "Atlas 的训练批量和学习率是多少？Orchid 测量运行时间用什么 GPU 和帧尺寸？成像温度如何标定？"
    primary = "Atlas was trained with a batch size of 16 and a learning rate of 0.025."
    detail = "Orchid measured the runtime on a single GPU using video frames of size 256 × 256."
    parent = _hit(1, primary)
    parent["text"] = primary + " " + detail
    rows = [parent, _hit(2, "The temperature was measured as 18 °C."),
            _hit(3, "Atlas is a deep model."), _hit(4, "An overview of the training procedure follows.")]
    before = deepcopy(rows)
    assert companion_passages(prompt, rows, full_library=True) == rows
    result = companion_passages(prompt, rows, current_paper=True)
    assert rows == before and len(result) == len(rows) and result[0] == parent
    child, = [h for h in result if h["meta"].get("local_companion_of") == 1]
    assert child["meta"]["local_evidence_excerpt"] == detail
    assert child["id"] == parent["id"] and child["meta"]["page_start"] == 1
    for change in ({"page_end": 2}, {"structured_kind": "table"}, {"evidence_ready": False}):
        blocked = deepcopy(rows)
        blocked[0]["meta"].update(change)
        assert companion_passages(prompt, blocked, current_paper=True) == blocked


def test_named_task_can_replace_a_related_task_but_not_an_independent_value():
    from kb.evidence_coverage import _complete_named_part
    from kb.evidence_excerpt_cues import Excerpt, excerpt_cues
    from kb.evidence_questions import question_parts

    parts = question_parts("怎样标定曝光？多少轮训练？Delta 去噪实验使用哪些数据集？")
    rows = [_hit(i, text) for i, text in enumerate([
        "The image exposure was calibrated.", "We used 30 epochs of training.",
        "We used Delta on deblurring datasets for evaluation.", "The calibration follows a fixed protocol.",
        "We evaluated Delta on two denoising datasets: Sound and Lake.",
    ], 1)]
    text = {i: h["text"] for i, h in enumerate(rows, 1)}
    cues = {i: excerpt_cues(parts, t) for i, t in text.items()}
    candidates = {i: Excerpt("study.md", t, set(), set(), 0, False, (), False, False, False, frozenset())
                  for i, t in text.items()}
    original = list(enumerate(rows[:4], 1))
    selected = original.copy()
    _complete_named_part(parts, rows, selected, cues, candidates)
    assert [i for i, _ in selected] == [1, 2, 5, 4]
    for extra in ({"local_table_row": True}, {"local_companion_of": 1}):
        selected = original.copy()
        protected = deepcopy(rows)
        protected[2]["meta"].update(extra)
        _complete_named_part(parts, protected, selected, cues, candidates)
        assert selected == original


def test_independent_chinese_requests_compete_for_six_slots_without_order_bias():
    from itertools import permutations

    from kb.multi_evidence_retrieval import diversify_evidence

    questions = ["相机的曝光时间是多少？", "传感器的温度是多少？", "光源的波长是多少？"]
    sentences = [
        "The overall system performed successfully.", "The camera exposure time was 25 ms.",
        "We maintained a sensor temperature of 18 °C.", "The light source wavelength was 852 nm.",
        "Each camera has an exposure time of 30 ms.", "The sensor temperature was 35 °C outdoors.",
        "A light source at a wavelength of 750 nm was added.",
    ]
    hits = [_hit(i, sentence) for i, sentence in enumerate(sentences, 1)]
    before = deepcopy(hits)
    results = {tuple(diversify_evidence("".join(order), hits, top_k=6)[:6]) for order in permutations(questions)}
    assert results == {(0, 1, 2, 3, 4, 5)}
    assert before == hits
    ordered = "按顺序" + "".join(reversed(questions))
    assert diversify_evidence(ordered, hits, top_k=6)[:4] == [0, 3, 2, 1]


def test_plain_chinese_detail_can_share_a_chunk_without_erasing_another_question():
    from kb.agent.companion_passages import companion_passages, visible_companions

    query = "训练批量和学习率是多少？质量评估使用什么指标？相机曝光如何标定？"
    primary = "We set the training batch size to 16 and the learning rate to 0.025."
    detail = "The quality metrics are RMSE and MAE."
    rows = [_hit(1, primary), _hit(2, "We calibrated the camera exposure in daylight."),
            _hit(3, "The camera exposure settings are shown below."), _hit(4, "A detailed overview follows.")]
    rows[0]["text"] += " " + detail
    before = deepcopy(rows)
    result = companion_passages(query, rows, current_paper=True)
    assert rows == before and result[:3] == rows[:3]
    assert result[-1]["meta"]["local_evidence_excerpt"] == detail
    assert result[-1]["meta"]["local_companion_of"] == 1
    assert result[-1]["id"] == rows[0]["id"]
    selected = visible_companions(query, result, list(enumerate(result[:3], 1)))
    assert {i for i, _ in selected} == {1, 2, 4}
    assert companion_passages(query, rows) == rows
    for tail in ("The quality metrics are in the appendix. RMSE and MAE improved.",
                 "The quality metrics include RMSE.", "<!-- kb_page: 2 -->\n" + detail):
        altered = deepcopy(rows)
        altered[0]["text"] = primary + "\n" + tail
        assert companion_passages(query, altered, current_paper=True) == altered
    blocked = [*rows[:2], _hit(3, "The training batch size was 4."), _hit(4, "We used a learning rate of 0.2.")]
    assert companion_passages(query, blocked, current_paper=True) == blocked


def test_only_independent_questions_share_an_internal_probe(monkeypatch):
    from itertools import permutations

    from kb import multi_evidence_retrieval as mer

    clauses = ["相机的曝光时间是多少？", "传感器的温度是多少？", "光源的波长是多少？"]
    probes = {"".join(order) for order in permutations(clauses)}
    expected = "".join(sorted(clauses))
    assert {mer.independent_lookup(q) for q in probes} == {expected}
    conditioned = ["在阴天，" + clauses[0], "传感器启动后，温度是多少？", clauses[2]]
    assert {mer.independent_lookup("".join(p)) for p in permutations(conditioned)} == {
        "".join(sorted(conditioned))
    }
    constrained = clauses[0] + "请核对原文，" + clauses[1] + clauses[2]
    assert mer.independent_lookup(constrained) == constrained
    prompt = "".join(clauses)
    for prefix in ("按顺序", "先问", "第一问", "其", "上述", "再问", "“原文”", "1. ", "与此前比较"):
        assert mer.independent_lookup(prefix + prompt) == prefix + prompt
    for suffix in ("再提高多少？", "它的呢？", "为什么？", "有多少？", "What about the sensor?"):
        q = "".join(clauses[:2]) + suffix
        assert mer.independent_lookup(q) == q
    index = BM25Retriever([_hit(1, "The camera was calibrated.")])
    calls = []

    def record(q, *args, **kwargs):
        calls.append(q)
        return [], [], q, False, []

    monkeypatch.setattr(mer, "_product_search", record)
    for options in ({}, {"current_paper": True}, {"full_library": True},
                    {"current_paper": True, "local_terms": ["subject"]},
                    {"current_paper": True, "source_slots": {"study.md": (0, 2)}}):
        mer.search_hits_with_fallback(prompt, index, 6, None, **options)
    assert calls == [prompt, expected, prompt, prompt, prompt]


def test_six_orders_reuse_the_same_local_probe_for_preview_and_display(tmp_path, monkeypatch):
    from itertools import permutations

    from kb.agent import tools
    from kb.store import save_docs_index, write_doc_chunks
    from tools.research_qa.visible_evidence_control import ask

    clauses = ["Nova 相机拍照时，曝光时间是多少？", "Vega 传感器的温度是多少？", "Orion 光源的波长是多少？"]
    phrases = [
        "The Nova camera exposure time was 25 ms.", "We maintained a Vega sensor temperature of 18 °C.",
        "The Orion light source wavelength was 852 nm.", "Each Nova camera has an exposure time of 30 ms.",
        "The Vega sensor temperature was 35 °C outdoors.", "A Orion light source at a wavelength of 750 nm was added.",
    ]
    rows = [_hit(i, line) for i, line in enumerate(phrases, 1)]
    for h in rows:
        del h["meta"]["local_evidence_excerpt"]
    write_doc_chunks(tmp_path, "study", rows)
    save_docs_index(tmp_path, {"study": {"num_chunks": len(rows), "index_status": "ready"}})
    seen = {"preview": [], "display": [], "question": []}

    def observe(module, name, stage, position):
        original = getattr(module, name)

        def wrapped(*args, **kwargs):
            seen[stage].append(args[position])
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapped)

    observe(runner, "prepare_local_passages", "preview", 1)
    observe(tools, "complementary_excerpts", "display", 0)
    observe(runner, "generate_grounded_answer", "question", 0)
    questions = ["".join(order) for order in permutations(clauses)]
    results = [ask(tmp_path, "study", q).displayed for q in questions]
    assert results[0] and all(r == results[0] for r in results)
    assert seen["question"] == questions
    assert seen["preview"] == seen["display"] == ["".join(sorted(clauses))] * 6
