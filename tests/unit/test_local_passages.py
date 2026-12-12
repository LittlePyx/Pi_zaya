from __future__ import annotations

import copy

from api.routers.chat import _build_local_evidence_system_a_plan
from kb.agent import runner, tools
from kb.agent.local_passage import prepare_local_passages
from kb.evidence_precision import cited_passage
from kb.retrieval_terms import read_terms, save_terms


def _hit(index, source, text, start=3, end=4):
    return {
        "id": str(index), "text": text,
        "meta": {"source_path": source, "source_name": "Optics", "chunk_id": str(index),
                 "page_start": start, "page_end": end, "block_id": f"block-{index}"},
    }


def test_local_turn_chooses_a_late_matching_sentence_and_binds_the_same_quote(tmp_path, monkeypatch):
    sentence = "In Fig. 2 the measured timing jitter at low bias is 30 ps."
    prefix = "Earlier work describes a separate process unrelated to this test. " * 18
    rows = [_hit(21, "papers/detector.md", prefix + sentence + " The remaining results are in the appendix.")]
    initial = copy.deepcopy(rows)
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    save_terms(tmp_path, [["光时差", "timing jitter"]], read_terms(tmp_path)["revision"])
    result = runner.run_research_agent("光时差", db_dir=tmp_path, settings=None, top_k=6, query_scope="library")
    answer = result["answer"]
    assert "第 3–4 页" in answer and "Fig. 2" in answer and "timing jitter" in answer and "[1]" in answer
    assert "Earlier work" not in answer and "appendix" not in answer
    hits, plan, paths = _build_local_evidence_system_a_plan(result["hits"])
    slot = plan["slots"][0]
    assert paths == ["papers/detector.md"]
    assert slot["evidence_quote"] == cited_passage(hits[0]) == sentence
    assert slot["candidate_hits"] == [hits[0]["meta"]["ref_answer_citation_num"]] == [1]
    assert (slot["page_start"], slot["page_end"], slot["block_id"]) == (3, 4, "block-21")
    assert rows == initial


def test_source_diversity_prefers_a_better_match_but_keeps_its_citation_number():
    rows = [
        _hit(1, "a.md", "The detector is tested using a reference clock."),
        _hit(2, "a.md", "The detector is tested for timing jitter across all channels."),
        *[_hit(i, f"{i}.md", f"This source includes test result {i} from the same detector.") for i in range(3, 6)],
    ]
    hits = prepare_local_passages(rows, "timing jitter", [], [])
    answer = tools._fallback_grounded_answer("timing jitter", hits)
    assert "page 3–4" in answer and "timing jitter" in answer and "[2]" in answer and "[1]" not in answer
    assert all(f"[{i}]" in answer for i in range(3, 6))
    assert [r["id"] for r in hits] == ["1", "2", "3", "4", "5"]
    assert "local_evidence_excerpt" not in rows[1]["meta"]


def test_excerpt_preserves_mathematics_and_marks_long_sentence_boundaries():
    text = "first part " * 55 + "the field E_0 is proportional to the peak flux " + "in the sample " * 45
    row = _hit(7, "a.md", text)
    hit, = prepare_local_passages([row], "peak flux", [], [])
    assert 0 < len(cited_passage(hit)) <= 340 and cited_passage(hit) in text
    rendered = tools._extract_readable_evidence_sentence(hit)
    assert "E_0" in rendered and "peak flux" in rendered and rendered.startswith("…") and rendered.endswith("…")


def test_whole_alias_lookup_respects_word_boundaries_and_the_selected_quote():
    false_match = _hit(1, "a.md", "This training routine examines sensor data.")
    direct = _hit(2, "b.md", "The AI system processed all sensor data.")
    chosen = _hit(3, "c.md", "This section discusses AI.")
    chosen["meta"]["citation_plan_evidence_quote"] = "An AI system is included for comparison."
    hits = prepare_local_passages([false_match, direct, chosen], "人工智能", [], ["AI"], exact_lookup=True)
    assert [row["id"] for row in hits] == ["2", "3"]
    assert cited_passage(hits[-1]) == chosen["meta"]["citation_plan_evidence_quote"]
    assert cited_passage({"text": "Original.", "meta": {"ref_snippets": 1}}) == "Original."


def test_multi_paper_glossary_lookup_prioritizes_prose_over_heading_and_loose_tokens(tmp_path, monkeypatch):
    rows = [
        _hit(1, "a.md", "## Convolutional neural network\nThis section outlines the model architecture."),
        _hit(2, "a.md", "A neural network uses neural connections to test the network."),
        _hit(3, "a.md", "The design uses convolutional neural networks to detect objects."),
        _hit(4, "b.md", "The convolutional neural network measures the signal amplitudes."),
        _hit(5, "c.md", "The convolutional neural network outperforms other models in an unrelated paper."),
    ]
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    save_terms(tmp_path, [["卷积神经网络", "convolutional neural network"]], read_terms(tmp_path)["revision"])
    result = runner.run_research_agent(
        "卷积神经网络", db_dir=tmp_path, query_scope="basket", top_k=2,
        selected_research_context={"items": [{"sourcePath": "a.md"}, {"sourcePath": "b.md"}]},
    )
    assert [h["id"] for h in result["hits"]] == ["3", "4"]
    assert "detect objects [1]" in result["answer"] and "signal amplitudes [2]" in result["answer"]
    assert "unrelated paper" not in result["answer"]


def test_offline_term_lookup_does_not_cite_partial_matches(tmp_path, monkeypatch):
    rows = [
        _hit(1, "a.md", "The dark current is stable, and the rate was affected by temperature."),
        _hit(2, "b.md", "The total count was recorded in the dark."),
        _hit(3, "c.md", "The device has a stable dark count rate."),
    ]
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    save_terms(tmp_path, [["暗计数率", "dark count rate"]], read_terms(tmp_path)["revision"])
    for scope in (
        {"query_scope": "current_paper", "current_source_path": "a.md"},
        {"query_scope": "basket", "selected_research_context": {"items": [{"sourcePath": "a.md"}, {"sourcePath": "b.md"}]}},
    ):
        result = runner.run_research_agent("暗计数率", db_dir=tmp_path, **scope)
        assert not result["agent_trace"].get("errors")
        assert not result["hits"] and "[1]" not in result["answer"]
        assert "未找到包含完整术语" in result["answer"] and "术语表" in result["answer"]
        english = runner.run_research_agent("dark count rate", db_dir=tmp_path, **scope)
        assert not english["hits"] and "No citable passage" in english["answer"]
    assert prepare_local_passages(rows[:2], "How is dark current measured?", [], ["dark count rate"])


def test_offline_term_lookup_handles_visual_breaks_inside_phrase():
    row = _hit(1, "a.md", "The dark count\nrate was measured during a separate experiment.")
    hits = prepare_local_passages([row], "暗计数率", [], ["dark count rate"], exact_lookup=True)
    assert len(hits) == 1 and cited_passage(hits[0]) == row["text"]
