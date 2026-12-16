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


def test_preview_and_saved_reference_keep_leading_signs_unit_powers_and_decimals():
    for measurement in ("-5.3 mV", ".75 ms", "-.25 V", "− 1.5 K", "10$^{3}$ K", "1.2 cm$^{2}$", "92 A cm$^{-2}$"):
        sentence = f"{measurement} was the measurement at the reference condition."
        for field in (None, "local_evidence_excerpt", "citation_plan_evidence_quote"):
            hit = _hit(1, "calibration.md", sentence, 1, 1)
            if field:
                hit["meta"][field] = sentence
            assert tools._extract_readable_evidence_sentence(hit).startswith(measurement)
            packet = _local_message_packet("What was the measurement?", [hit])
            assert measurement in packet["rendered_body"]
            assert sentence == packet["cite_details"][0]["reader_evidence_quote"]
    sample = _hit(1, "x.md", "The authors$^{2,3}$ recorded a gain of 10$^{-3}$ in this setup.")
    assert tools._extract_readable_evidence_sentence(sample) == "The authors recorded a gain of 10$^{-3}$ in this setup"


def test_clipped_display_cannot_turn_the_start_of_a_value_into_a_smaller_measurement():
    from kb.excerpt_boundaries import clip_display

    for token in ("234.75", "-0.006", "1e-8", "10$^{3}$", "cm$^{-2}$", "10⁻³"):
        sentence = "The measured response was " + token + " at the sensor."
        start = sentence.index(token)
        for limit in range(start + 1, start + len(token)):
            assert clip_display(sentence, limit) == "The measured response was"
    assert clip_display("测得响应为0.24伏", 7) == "测得响应为"
    assert clip_display("中文测试原文", 4) == "中文测试"


def test_chinese_source_window_does_not_turn_a_negative_number_positive_or_clip_its_exponent():
    from kb.agent.local_passage import _preview
    from kb.excerpt_boundaries import measurement_window

    for token in ("-5.35", "− 5.35", ".75", "1.23e-15", "10$^{3}$", "10⁻³", "2.3cm$^{-2}$"):
        sentence = "前文" * 12 + token + "毫伏" + "后文" * 36
        start = sentence.index(token)
        for cut in range(start + 1, start + len(token)):
            a, b = measurement_window(sentence, cut, cut + 28, 28)
            assert b - a <= 28 and sentence[a:b].startswith(token)
            quote, left, right = _preview(sentence, 0, cut)
            assert quote == sentence[:start] and not left and right
    text = "前文" * 3 + "-25.4毫伏" + "后文" * 20
    assert _preview(text, 13, 18)[0].startswith("-25.4")


def test_local_excerpt_reopen_replays_only_complete_sentences_inside_the_original_page():
    from kb.excerpt_boundaries import displayed_excerpt

    query = "What is the camera resolution? How long is the detector latency? What is the sampling rate?"
    first = "The camera resolution was set to 420 pixels."
    second = "Detector latency was measured to be 16 ms."
    last = "Our measured sampling rate was 55 kHz."
    filler = "The supporting implementation is described in the appendix. " * 3
    source = first + " " + filler + second + " " + filler + last
    row = _hit(1, "a.md", source, start=7, end=7)
    hit, = prepare_local_passages([row], query, [], [])
    meta = hit["meta"]
    assert "local_excerpt_joined" not in row["meta"]
    assert cited_passage(hit) == source and len(source) > 340
    visible = " […] ".join([first, second, last])
    assert displayed_excerpt(source, meta) == visible
    packet = _local_message_packet(query, [hit])
    assert visible.rstrip(".") in packet["rendered_body"]
    assert filler.strip() not in packet["rendered_body"]
    card, = packet["cite_details"]
    assert card["reader_evidence_quote"] == card["evidence_quote"] == source
    assert card["page_start"] == card["page_end"] == 7 and card["block_id"] == "block-1"
    for bad in (None, [[0, 4]], [[4, 6]], [[False, 5]], [[7, 50], [5, 10]], [[1, 9999]]):
        assert not displayed_excerpt(source, {**meta, "local_excerpt_gaps": bad})

    def corrupt(message, numbered, slots):
        numbered[0]["meta"]["local_excerpt_gaps"][0][0] -= 2

    assert not _local_message_packet(query, [copy.deepcopy(hit)], edit=corrupt)["cite_details"]


def test_excerpt_never_elides_a_qualification_structural_boundary_or_unknown_page():
    query = "How long was detector latency? What was the sampling rate?"
    first = "The detector latency was 23 ms."
    second = "The sampling rate was 55 kHz."
    for gap in ("However, that value was superseded.", "The value holds only at room temperature.",
                "This does not apply in production.", "上述结论仅限低温环境。", "\n<!-- kb_page: 5 -->\n",
                "\n# Other experiments\n", "\n| Sample | Aperture |\n"):
        source = f"{first} {gap} {second}"
        item, = prepare_local_passages([_hit(1, "a.md", source, 4, 4)], query, [], [])
        assert not item["meta"].get("local_excerpt_joined"), gap
        assert cited_passage(item) in (first, second), gap
    for a, b in ((4, 5), (None, None), (0, 0), (4, None)):
        row = _hit(1, "a.md", first + " " + second, a, b)
        hit, = prepare_local_passages([row], query, [], [])
        assert cited_passage(hit) in (first, second)
    adjacent = _hit(2, "a.md", first + " " + second, 3, 3)
    item, = prepare_local_passages([adjacent], query, [], [])
    assert cited_passage(item) == adjacent["text"]
    assert " […] " not in tools._fallback_grounded_answer(query, [item])


def test_adjacent_method_and_condition_stay_together_when_reopened():
    from kb.excerpt_boundaries import displayed_excerpt

    query = "How does the tile size change? How are the position vectors adjusted?"
    first = ("In this configuration the tile size is held constant when the resolution increases, "
             "which produces a larger set of image positions than in the original experiment.")
    second = ("However, the position vectors only remain valid when the detector occupies "
              "exactly the same coordinate system as in the calibration run.")
    third = "We therefore adjust the position vectors by interpolation onto the new coordinate grid."
    text = " ".join([first, second, third])
    assert 340 < len(text) <= 480
    hit, = prepare_local_passages([_hit(1, "a.md", text, 4, 4)], query, [], [])
    assert displayed_excerpt(text, hit["meta"]) == text
    packet = _local_message_packet(query, [hit])
    assert second in packet["rendered_body"] and "interpolation" in packet["rendered_body"]
    assert packet["cite_details"][0]["reader_evidence_quote"] == text
    assert not displayed_excerpt(text, {**hit["meta"], "page_end": 5})
    assert not displayed_excerpt(text, {**hit["meta"], "local_excerpt_gaps": [
        [len(first), len(first) + 2 + len(second)]]})


def test_named_setup_and_following_defaults_fit_without_moving_a_page_marker():
    query = "How does the baseline correction work? Which default learning rate is used for Astra?"
    name = "Algorithm 3. Astra uses an adaptive update."
    params = "Good default settings are α = 0.004 and δ = 4e−8."
    other = "The baseline learning rate correction is explained in Appendix D."
    for gap, valid in [(" See details below. ", True), (" However, this was withdrawn. ", False),
                       ("\n<!-- kb_page: 12 -->\n", False)]:
        raw = name + gap + params + " " + other
        hit, = prepare_local_passages([_hit(1, "a.md", raw, 11, 11)], query, [], [])
        excerpt = cited_passage(hit)
        assert excerpt in raw
        assert ("Astra" in excerpt and "0.004" in excerpt) is valid
        assert "<!-- kb_page:" not in excerpt
        if valid:
            assert "4e−8" in _local_message_packet(query, [hit])["rendered_body"]


def test_gap_cannot_hide_the_start_of_a_different_dataset_or_training_stage():
    from kb.excerpt_boundaries import displayed_excerpt, safe_gap

    a = "The first image set contains 65,000 examples."
    b = "We train on 200 examples in this experiment."
    for gap in (" Vega Dataset. ", " Control cohort:\n", " The model converged. Fine-tuning. ",
                " 基准数据集。", "开发结果。微调："):
        assert not safe_gap(gap)
        raw = a + gap + b
        assert not displayed_excerpt(raw, {"local_excerpt_joined": True, "local_evidence_excerpt": raw,
                                           "page_start": 1, "page_end": 1,
                                           "local_excerpt_gaps": [[len(a), len(a + gap)]]})


def test_compared_datasets_keep_both_names_and_do_not_transfer_the_next_setting():
    query = "Which datasets are compared? How large is the batch size during training?"
    original = ("We used observations from the Lumen Dataset. Helix Dataset. "
                "We collected observations from another facility.")
    text = original + " During training the batch size was set to 24."
    item, = prepare_local_passages([_hit(1, "a.md", text, 5, 5)], query, [], [])
    assert cited_passage(item) == original
    assert original.rstrip(".") in _local_message_packet(query, [item])["rendered_body"]
    item, = prepare_local_passages([_hit(2, "a.md", text, 5, 6)], query, [], [])
    assert not item["meta"].get("local_excerpt_joined")


def test_two_conditions_keep_both_measurements_and_bind_the_original_interval():
    from kb.excerpt_boundaries import displayed_excerpt

    query = "Which pulse width and batch size were used for calibration? How did the batch size change for acquisition?"
    first = ("For calibration we used a pulse width of 10 ms and a batch size of 512 samples "
             "to measure the average response of the detector in the reference laboratory setup "
             "across several different instrument configurations before the final series of recorded observations.")
    second = ("For acquisition we used a batch size of 64 samples to reduce the time between "
              "frame updates during continuous operation.")
    gap = "The additional instrument specifications are listed separately."
    text = f"{first} {gap} {second}"
    hit, = prepare_local_passages([_hit(1, 'a.md', text, 7, 7)], query, [], [])
    visible = displayed_excerpt(text, hit["meta"])
    assert 340 < len(visible) <= 480 and visible == first + " […] " + second
    packet = _local_message_packet(query, [hit])
    assert visible.rstrip(".") in packet["rendered_body"]
    assert packet["cite_details"][0]["reader_evidence_quote"] == text
    assert len(tools._extract_readable_evidence_sentence(hit, max_chars=140)) <= 141
    for gap in ("This does not apply at high temperatures.", "<!-- kb_page: 8 -->"):
        blocked = f"{first} {gap} {second}"
        item, = prepare_local_passages([_hit(1, 'a.md', blocked, 7, 7)], query, [], [])
        assert not item["meta"].get("local_excerpt_joined")
    across, = prepare_local_passages([_hit(1, 'a.md', text, 7, 8)], query, [], [])
    assert not across["meta"].get("local_excerpt_joined")


def test_illustration_labels_do_not_displace_a_more_specific_result_or_an_explicit_source():
    query = "What pulse repetition rate was used? What was the detector latency?"
    labels = "Emitter\nTarget\nMirror\nPulse\nDetector\nLens\nDriver\nLens\nControl\nFig. 2."
    rows = [
        _hit(1, "a.md", "The pulse repetition rate was 12 MHz."),
        _hit(2, "b.md", labels + " Diagram of power connections."),
        _hit(3, "a.md", "Only 13 detector channels were used."),
        _hit(4, "a.md", "The pulse repetition rate was 15 MHz in the other setting."),
        _hit(5, "a.md", "The detector latency was 92 ms when the array was operated continuously."),
    ]
    for hit in rows:
        hit["meta"]["local_evidence_excerpt"] = hit["text"]
    rows[1]["meta"]["local_evidence_excerpt"] = labels
    original = copy.deepcopy(rows)

    def render(scope, question=query):
        return tools._fallback_grounded_answer(question, rows, agent_notes={"research_run": {"query_scope": scope}})

    answer = render("library")
    assert "[5]" in answer and "[2]" not in answer and rows == original
    assert "[2]" in render("basket") and "[2]" in render("")
    for prefix in ("In Figure 2, ", "Compare these studies. ", "按图 2 核对。"):
        assert "[2]" in render("library", prefix + query)
    rows[1]["meta"]["local_phrase_match"] = True
    assert "[2]" in render("library")


def test_specific_measurement_requires_duplicate_phrase_and_strictly_better_facet_coverage():
    query = "What was the frame rate? What was the sensor latency?"
    rows = [
        _hit(1, "a.md", "The frame rate was 75 Hz."),
        _hit(2, "a.md", "The sensor was mounted on 15 rails."),
        _hit(3, "a.md", "The sensor was attached to 12 connectors."),
        _hit(4, "a.md", "The frame rate was 40 Hz."),
        _hit(5, "a.md", "The frame rate was 89 Hz with a sensor latency of 42 ms."),
    ]
    for hit in rows:
        hit["meta"]["local_evidence_excerpt"] = hit["text"]
    assert "[4]" in tools._fallback_grounded_answer(query, rows)
    rows[3]["text"] += " The calibration procedure followed."
    answer = tools._fallback_grounded_answer(query, rows)
    assert "[1]" in answer and "[5]" in answer and "[4]" not in answer
    rows[0] = _hit(1, "a.md", "A prior article reported other measurements.")
    assert "[4]" in tools._fallback_grounded_answer(query, rows)


def test_long_multi_question_preview_keeps_the_measured_words_and_clipping_flags():
    query = "What was the sampling rate? What was the sensor latency?"
    text = ("We evaluated several different reference devices " * 11
            + "and the measured sampling rate was 75 kHz " + "under continuous operation " * 24 + ".")
    hit, = prepare_local_passages([_hit(1, "a.md", text, 4, 4)], query, [], [])
    quote = cited_passage(hit)
    assert "75 kHz" in quote and quote in text and len(quote) <= 340
    assert hit["meta"]["excerpt_left_clipped"] and hit["meta"]["excerpt_right_clipped"]
    packet = _local_message_packet(query, [hit])
    assert packet["rendered_body"].count("…") == 2
    assert packet["cite_details"][0]["reader_evidence_quote"] == quote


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


def test_absence_and_universal_prompts_limit_the_notice_to_visible_material():
    from kb.agent.local_passage import local_scope_notice

    query = "What was the measured X500 efficiency? If missing, do not invent an estimate."
    visible = "The X5000 showed an improvement of 40% in the first trial."
    notice = local_scope_notice(query, visible, zh=False)
    assert "do not contain “X500”" in notice and "40%" not in notice
    assert not split_answer_claims(notice)
    assert "do not contain" not in local_scope_notice(query, "X500 was tested.", zh=False)
    assert not local_scope_notice("What is the temperature?", visible, zh=False)
    assert not local_scope_notice(query, "", zh=False)
    for question, expected in (("Are the findings always valid?", "exceptions"),
                               ("若没有这项试验，不要用其他结果代替。", "核对原文"),
                               ("是否始终有效？", "例外条件")):
        item = local_scope_notice(question, visible, zh=not question.isascii())
        assert expected in item and not split_answer_claims(item)
    row = _hit(1, "a.md", visible, 2, 2)
    packet = _local_message_packet(query, [row])
    assert notice in packet["rendered_body"] and len(packet["cite_details"]) == 1
    assert packet["cite_details"][0]["reader_evidence_quote"] == visible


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


def test_prose_lookup_cannot_bind_image_paths_or_bridge_display_math():
    from kb.agent.excerpt_context import prose_ranges

    first = "We measured the bias effect at low temperature"
    next_sentence = "The detector warmed up rapidly."
    for link in ("![Figure 8](./assets/page_3_fig_1.png)", "\n![Figure 8](./assets/page_3_fig_1.png)\n",
                 "\n$$\nR = 0.20\n$$\n"):
        text = f"{first} {link} {next_sentence}"
        row = _hit(8, "a.md", text, end=3)
        assert [text[a:b].strip() for a, b in prose_ranges(text) if text[a:b].strip()] == [first, next_sentence]
        for q, exact in (("bias effect", True), ("How was the bias effect measured?", False)):
            hit, = prepare_local_passages([row], q, [], [], exact_lookup=exact)
            assert cited_passage(hit) == first
            assert tools._extract_readable_evidence_sentence(hit) == first + "…"
        other, = prepare_local_passages([row], "detector", [], [], exact_lookup=True)
        assert cited_passage(other) == next_sentence
        if "![" in link:
            assert not prepare_local_passages([row], "assets", [], [], exact_lookup=True)
            assert not tools._extract_readable_evidence_sentence(row)
    whole, = prepare_local_passages([_hit(9, "a.md", first + ".\n" + link)], "bias effect", [], [])
    assert not whole["meta"].get("excerpt_right_clipped")


def test_long_score_preview_keeps_the_parenthesized_value_when_the_opening_is_generic():
    from api.local_sentence_context import _sentence

    query = "What are the AuroraSet evaluation results? Which steps were used in the initial test of Orion?"
    detail = (" results for the study across multiple test groups under a shared evaluation protocol, including "
              "measuring run time on each system, recording classifier accuracy and summarizing the results for "
              "all reference models in five setup configurations, with an AuroraSet evaluation score of 82.3% "
              "(6.2 points of absolute improvement).")
    sentence = "It reports the latest available" + detail
    hit, = prepare_local_passages([_hit(1, "a.md", sentence, 4, 4)], query, [], [])
    quote = cited_passage(hit)
    assert len(quote) <= 340 and sentence.endswith(quote)
    assert hit["meta"]["excerpt_left_clipped"] and not hit["meta"]["excerpt_right_clipped"]
    assert _sentence(hit, quote) == sentence
    packet = _local_message_packet(query, [hit])
    assert "82.3% (6.2 points of absolute improvement)" in packet["rendered_body"]
    assert packet["rendered_body"].count("…") == 1
    assert packet["cite_details"][0]["reader_evidence_quote"] == quote

    for start in ["It reports only those available", "It reports 22 training steps and",
                  "It reports initial test stages", "It reports Orion scores and all"]:
        row, = prepare_local_passages([_hit(1, "a.md", start + detail, 4, 4)], query, [], [])
        assert cited_passage(row).startswith(start)
