from __future__ import annotations

import copy

from api.routers.chat import _build_local_evidence_system_a_plan
from kb.agent import runner, tools
from kb.agent.local_passage import prepare_local_passages
from kb.agent.verifier import split_answer_claims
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


def test_overlapping_chunks_can_supply_different_sentences_without_changing_the_bound_source():
    query = "What controls sensor latency? How is the combined sample rate calibrated?"
    repeat = "The combined sample rate is calibrated against the sensor reference clock."
    second = "The detector buffer controls sensor latency."
    rows = [_hit(1, "a.md", repeat), _hit(2, "a.md", repeat + " " + second),
            _hit(3, "b.md", repeat + " " + second)]
    hits = prepare_local_passages(rows, query, [], [])
    assert [cited_passage(row) for row in hits] == [repeat, second, repeat]
    assert [h["meta"]["block_id"] for h in hits] == ["block-1", "block-2", "block-3"]
    rows[1]["meta"]["citation_plan_evidence_quote"] = repeat
    assert cited_passage(prepare_local_passages(rows, query, [], [])[1]) == repeat
    assert cited_passage(prepare_local_passages(rows[:1], query, [], [])[0]) == repeat


def test_offline_multi_question_can_display_a_later_measurement_at_its_own_index():
    query = "How was the sensor tested? What was the measured frame rate?"
    rows = [
        _hit(1, "a.md", "The sensor was tested in a dark room."),
        _hit(2, "b.md", "The reference sensor was tested separately in daylight."),
        _hit(3, "a.md", "The measured response of the sensor was 20 ms."),
        _hit(4, "a.md", "The sensor was supplied by a partner laboratory."),
        _hit(5, "a.md", "The measured frame rate was 80 Hz.", start=7, end=7),
    ]
    # Preserve one item per represented paper before filling extra slots.
    hits = prepare_local_passages(rows, query, [], [])
    before = copy.deepcopy(hits)
    answer = tools._fallback_grounded_answer(query, hits)
    assert "page 7" in answer and "80 Hz [5]" in answer and "[4]" not in answer
    assert "showing 4 of 5" in answer
    assert not any("showing 4 of 5" in part for part in split_answer_claims(answer))
    cn = tools._fallback_grounded_answer("sensor 如何测试？frame rate 是多少？", hits)
    assert "本次展示 5 条候选中的 4 条" in cn and "保留本次结果" in cn
    assert not any("分项检索" in part for part in split_answer_claims(cn))
    assert split_answer_claims(cn.splitlines()[-1]) == []
    assert split_answer_claims(answer.splitlines()[-1]) == []
    assert "showing" not in tools._fallback_grounded_answer(query, hits[:3])
    assert all(f"[{i}]" in answer for i in (1, 2, 3))
    assert len(answer.split("\n- ")) == 5 and hits == before
    for original in ("The sensor had a secondary peak of 92 Hz.",
                     "Only 23 sensor channels were tested.",
                     "The frame metadata was saved during the run."):
        rows[3]["text"] = original
        answer = tools._fallback_grounded_answer(query, prepare_local_passages(rows, query, [], []))
        assert "[4]" in answer and "[5]" not in answer
    rows[3]["text"] = "The sensor was supplied by a partner laboratory."
    for key, value in [("citation_plan_evidence_quote", rows[3]["text"]), ("local_phrase_match", True)]:
        locked = copy.deepcopy(hits)
        locked[3]["meta"][key] = value
        assert "[4]" in tools._fallback_grounded_answer(query, locked)
    # A different paper may not take the repeated source's slot.
    other = copy.deepcopy(hits)
    other[4]["meta"]["source_path"] = "b.md"
    assert "[4]" in tools._fallback_grounded_answer(query, other)
    for key, value in [("evidence_ready", False), ("local_evidence_excerpt", "The measured frame rate was 300 Hz.")]:
        unsafe = copy.deepcopy(hits)
        unsafe[4]["meta"][key] = value
        assert "[4]" in tools._fallback_grounded_answer(query, unsafe)
    assert "[4]" in tools._fallback_grounded_answer("What was the frame rate?", hits)
    assert "showing" not in tools._fallback_grounded_answer("What was the frame rate?", hits)


def _local_message_packet(query, hits, *, edit=None, packet_only=False):
    from api.chat_render import enrich_messages_with_reference_render

    answer = tools._fallback_grounded_answer(query, hits)
    numbered, plan, paths = _build_local_evidence_system_a_plan(hits)
    message = {"id": 25, "role": "assistant", "content": answer, "meta": {
        "refs_user_msg_id": 24, "local_evidence_only": True, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
        "paper_guide_contracts": {"render_packet": {"rendered_body": "stale [1](#kb-cite-old)",
                                                     "cite_details": [{"anchor": "kb-cite-old", "num": 1}]}},
    }}
    if edit:
        edit(message, numbered, plan["slots"])
    saved = copy.deepcopy((message, numbered))
    record, = enrich_messages_with_reference_render(
        [message], {24: {"hits": numbered}}, conv_id="demo", render_packet_only=packet_only,
    )
    assert (message, numbered) == saved
    assert record["refs_user_msg_id"] == 24
    packet = record["meta"]["paper_guide_contracts"]["render_packet"]
    if not packet_only:
        assert packet["rendered_body"] == record["rendered_body"]
        assert packet["cite_details"] == record["cite_details"]
    assert "kb-cite-old" not in str(packet)
    return packet


def test_reopened_local_excerpts_bind_the_original_hit_not_page_numbers_or_the_nearest_title():
    import re

    query = "How was the sensor tested? What was the measured frame rate?"
    rows = [
        _hit(1, "a/a.md", "As shown in Fig. 2, the sensor was tested in a dark room.", 12, 13),
        _hit(2, "a/a.md", "Last, the measured response of the sensor was 20 ms (Fig. 4 right vs. left).", 15, 15),
        _hit(3, "a/a.md", "The sensor was supplied by a partner laboratory.", 16, 16),
        _hit(4, "a/a.md", "The measured frame rate was 80 Hz.", 17, 17),
        _hit(5, "b/a.md", "The reference sensor was tested separately in daylight.", 10, 10),
    ]
    for row in rows:
        row["meta"]["source_name"] = "1512.03385"
    hits = prepare_local_passages(rows, query, [], [])
    for prompt in (query, "sensor 如何测试？frame rate 是多少？"):
        packet = _local_message_packet(prompt, hits)
        assert packet == _local_message_packet(prompt, hits, packet_only=True)
        links = re.findall(r"\[(\d+)\]\(#(kb-cite-[^\s)]+)\)", packet["rendered_body"])
        by_anchor = {d["anchor"]: d for d in packet["cite_details"]}
        assert len(links) == len(by_anchor) == 4
        assert [int(n) for n, _ in links] == [1, 2, 1, 1]
        assert "#kb-cite-" not in packet["copy_markdown"]
        for (num, anchor), index in zip(links, (1, 5, 2, 4)):
            detail = by_anchor[anchor]
            hit = hits[index - 1]
            assert detail["num"] == int(num) and detail["answer_hit_num"] == index
            assert detail["evidence_quote"] == detail["reader_evidence_quote"] == hit["text"]
            quotes = [s["text"] for s in detail["card_view"]["sections"] if s["id"] == "evidence"]
            assert quotes == [hit["text"]]
            for field in ("source_path", "page_start", "page_end", "block_id"):
                assert detail[field] == hit["meta"][field]


def test_unmatched_long_fallback_cannot_take_a_sentence_outside_the_saved_quote():
    prefix = ("Earlier observations describe the sensor calibration in this experimental setup " * 2 + ". ") * 6
    tail = "Later observations discuss a separate comparison among several instruments " * 4 + "."
    assert len(prefix) > 900
    row = _hit(1, "a.md", prefix + tail)
    hits = prepare_local_passages([row], "Why is a mask required?", [], [])
    assert "local_evidence_excerpt" not in hits[0]["meta"]
    packet = _local_message_packet("Why is a mask required?", hits, packet_only=True)
    assert len(packet["cite_details"]) == 1
    quote = packet["cite_details"][0]["reader_evidence_quote"]
    assert quote == row["text"][:900].strip()
    assert "Earlier observations" in packet["rendered_body"]
    assert "Later observations" not in packet["rendered_body"]
    assert row == hits[0] and row["text"].endswith(tail)


def test_local_render_rejects_changed_or_unbacked_excerpts_and_stale_cache():
    rows = [_hit(1, "a.md", "The measured timing jitter at low bias is 30 ps.", 3, 4)]
    hits = prepare_local_passages(rows, "timing jitter", [], [])
    for edit in (
        lambda m, h, s: m.update(content=m["content"].replace("30 ps", "50 ps")),
        lambda m, h, s: s[0].update(page_end=5),
        lambda m, h, s: s[0].update(candidate_hits=[7]),
        lambda m, h, s: s[0].update(evidence_quote="A different reading of 40 ps."),
        lambda m, h, s: m["meta"].update(canonical_hit_paths=["b.md"]),
        lambda m, h, s: h[0]["meta"].update(source_path="b.md"),
        lambda m, h, s: h[0]["meta"].update(evidence_ready=False),
        lambda m, h, s: h[0]["meta"].update(ref_answer_citation_num=3),
        lambda m, h, s: h[0].update(text="No such measurement appears in the local passage."),
        lambda m, h, s: h.clear(),
        lambda m, h, s: m.update(id="invalid"),
        lambda m, h, s: h[0].update(meta=None),
    ):
        packet = _local_message_packet("timing jitter", hits, edit=edit)
        assert "measured timing jitter" in packet["rendered_body"]
        assert not packet["cite_details"]
        assert "#kb-cite-" not in packet["rendered_body"]
