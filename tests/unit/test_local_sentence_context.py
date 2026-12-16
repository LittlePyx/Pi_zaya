from __future__ import annotations

from copy import deepcopy
import hashlib

import pytest

from api.chat_render import enrich_messages_with_reference_render
from api.local_evidence_render import build_local_evidence_system_a_plan
from kb.agent.local_passage import _preview
from kb.agent.tools import _fallback_grounded_answer


_SENTENCE = (
    "We obtained the highest recall score in the second training run across eight small test collections "
    "using a single set of parameters selected by the validation routine before the experiment, with each "
    "test collection sampled at the same rate and evaluated by the same group of reviewers under two "
    "independent protocols, with no additional training or changes to the criteria for inclusion, "
    "but the improvement was only significant for the smaller of the two models."
)
_MARKER = "<!-- kb_page: 7 -->\n\n"


def _conversation(tmp_path, monkeypatch, sentence=_SENTENCE, *, offset=0, scope="library"):
    monkeypatch.setenv("KB_MD_DIR", str(tmp_path))
    monkeypatch.setattr("api.deps.load_prefs", lambda: {})
    path = tmp_path / "Training.md"
    text = "The following comparison uses the results in the supplement. " + sentence
    if sentence.endswith("."):
        text += " We repeated this twice."
    path.write_text(_MARKER + text, encoding="utf-8")
    quote, left, right = _preview(sentence, offset)
    hits = [{"text": text, "meta": dict(source_path=str(path), page_start=7, page_end=7, local_evidence_excerpt=quote,
                                         excerpt_left_clipped=left, excerpt_right_clipped=right)}]
    prompt = "How was the training score measured?"
    numbered, plan, paths = build_local_evidence_system_a_plan(hits)
    refs = {"hits": numbered, "prompt": prompt, "prompt_sig": hashlib.sha1(prompt.encode()).hexdigest()[:16]}
    user = {"id": 11, "role": "user", "content": prompt}
    context = dict(query_scope=scope, requested_query_scope=scope, selected_research_context_count=0,
                   current_source_path=str(path) if scope == "current_paper" else "")
    answer = {"role": "assistant", "id": 12, "content": _fallback_grounded_answer(prompt, hits), "meta": {
        "agent_trace": {"context": context}, "local_sentence_contexts": [{"slot": 10}],
        "local_evidence_only": True, "refs_user_msg_id": 11, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    return user, answer, refs, path


def _render(user, answer, refs, packet=True):
    before = deepcopy((user, answer, refs))
    result = enrich_messages_with_reference_render([user, answer], {11: refs}, conv_id="test",
                                                    render_packet_only=packet)[-1]
    assert before == (user, answer, refs)
    return result


@pytest.mark.parametrize("offset,scope,packet", [(0, "current_paper", True), (174, "library", False),
                                                  (440, "current_paper", False)])
def test_expand_only_same_clipped_sentence_without_modifying_the_answer_or_card(tmp_path, monkeypatch, offset, scope, packet):
    user, answer, refs, _ = _conversation(tmp_path, monkeypatch, offset=offset, scope=scope)
    result = _render(user, answer, refs, packet)
    row, = result["meta"]["local_sentence_contexts"]
    packet = result["meta"]["paper_guide_contracts"]["render_packet"]
    card, = packet["cite_details"]
    assert row == dict(anchor=card["anchor"], slot=1, page=7, sentence=_SENTENCE)
    assert result["content"] == answer["content"] and _SENTENCE not in packet["rendered_body"]
    assert card["reader_evidence_quote"] == card["evidence_quote"] == _preview(_SENTENCE, offset)[0]


@pytest.mark.parametrize("change", [
    "edited", "missing", "corrupt", "heading", "table", "tail", "citation", "outside", "moved", "repeat",
    "ambiguous", "source", "split", "multi", "type", "slot", "no_prompt", "stale_prompt", "previous", "owner",
    "blocked", "basket", "count", "selection", "implicit", "current", "no_context", "flags", "duplicate", "saved",
])
def test_unverified_extensions_are_discarded_even_if_the_stored_turn_mentions_an_old_one(tmp_path, monkeypatch, change):
    user, answer, refs, path = _conversation(tmp_path, monkeypatch)
    result = _render(user, answer, refs)
    assert len(result["meta"]["local_sentence_contexts"]) == 1
    meta = answer["meta"]
    ctx = meta["agent_trace"]["context"]
    slot = meta["answer_quality"]["citation_plan"]["slots"][0]
    hit = refs["hits"][0]
    text = path.read_text(encoding="utf-8")
    if change == "edited":
        path.write_text(text.replace("smaller", "larger"), encoding="utf-8")
    elif change == "missing":
        path.unlink()
    elif change == "corrupt":
        path.write_bytes(b"\xff\xff")
    elif change in {"heading", "table", "tail"}:
        prefix = {"table": "| ", "heading": "### ", "tail": "Unless otherwise stated, "}[change]
        path.write_text(_MARKER + prefix + _SENTENCE, encoding="utf-8")
    elif change == "citation":
        answer["content"] = answer["content"].replace("highest", "lowest")
    elif change == "outside":
        monkeypatch.setenv("KB_MD_DIR", str(tmp_path / "elsewhere"))
    elif change == "moved":
        path.write_text(text.replace("page: 7", "page: 8"), encoding="utf-8")
    elif change == "repeat":
        path.write_text(text + "\n\n" + _SENTENCE, encoding="utf-8")
    elif change == "ambiguous":
        path.write_text(text + "\n\n<!-- kb_page: 07 -->\n", encoding="utf-8")
    elif change == "source":
        meta["canonical_hit_paths"][0] = str(tmp_path / "other.md")
    elif change == "split":
        path.write_text(text.replace("smaller", "\n<!-- kb_page: 8 -->\nsmaller"), encoding="utf-8")
    elif change == "multi":
        slot["page_end"] = hit["meta"]["page_end"] = 8
    elif change == "type":
        slot["page_end"] = 7.0
    elif change == "slot":
        slot["anchor_id"] = "not-this-slot"
    elif change == "no_prompt":
        refs.pop("prompt_sig")
    elif change == "stale_prompt":
        refs["prompt_sig"] = "0" * 16
    elif change == "previous":
        user["content"] = "How was this score computed?"
    elif change == "owner":
        meta.pop("refs_user_msg_id")
    elif change == "blocked":
        meta["answer_quality"]["has_hits"] = False
    elif change == "basket":
        ctx.update(query_scope="basket", requested_query_scope="basket")
    elif change == "count":
        ctx["selected_research_context_count"] = False
    elif change == "selection":
        ctx["selected_research_context_count"] = 1
    elif change == "implicit":
        ctx["requested_query_scope"] = ""
    elif change == "current":
        ctx.update(query_scope="current_paper", requested_query_scope="current_paper", current_source_path="other.md")
    elif change == "no_context":
        meta.pop("agent_trace")
    elif change == "flags":
        hit["meta"]["excerpt_right_clipped"] = False
    elif change == "duplicate":
        hit["text"] += " " + _SENTENCE
    elif change == "saved":
        hit["text"] = hit["text"].replace("smaller", "larger")
    updated = _render(user, answer, refs)
    assert not updated["meta"].get("local_sentence_contexts")
    if change == "edited":
        assert updated["render_cache_key"] != result["render_cache_key"]
        assert updated["meta"]["paper_guide_contracts"] == result["meta"]["paper_guide_contracts"]


@pytest.mark.parametrize("sentence", [
    "Results\n" + _SENTENCE, "Table 6: " + _SENTENCE, _SENTENCE[:374], _SENTENCE.replace("but", "1 10 15 19 but"),
    _SENTENCE[:-1] * 3 + ".", _SENTENCE.replace("the second", "the second |"),
    _SENTENCE.replace("test collection", "test collection.2 Thus, every test collection"),
])
def test_no_guess_for_flattened_layouts_truncated_chunks_or_notes(tmp_path, monkeypatch, sentence):
    user, answer, refs, _ = _conversation(tmp_path, monkeypatch, sentence)
    result = _render(user, answer, refs)
    assert not result["meta"].get("local_sentence_contexts")


def test_chinese_qualifier_and_adjacent_sentences_without_spaces(tmp_path, monkeypatch):
    full = "在近距离测试中，" + "研究人员将处理前后的图像随机分为若干组并分别测量，" * 14 + "但仅有第一组改善。"
    user, answer, refs, path = _conversation(tmp_path, monkeypatch, full)
    consecutive = "输入图像经过采样。" + full + "分析结束。"
    refs["hits"][0]["text"] = consecutive
    path.write_text(_MARKER + consecutive, encoding="utf-8")
    result = _render(user, answer, refs)
    assert result["meta"]["local_sentence_contexts"][0]["sentence"] == full


@pytest.mark.parametrize("label", ["Methods", "摘要", "Example University\nAbstract"])
def test_context_of_a_new_prose_only_preview_excludes_the_standalone_header(tmp_path, monkeypatch, label):
    user, answer, refs, path = _conversation(tmp_path, monkeypatch)
    text = label + "\n" + _SENTENCE
    path.write_text(_MARKER + text, encoding="utf-8")
    refs["hits"][0]["text"] = text
    result = _render(user, answer, refs)
    item, = result["meta"]["local_sentence_contexts"]
    assert item["sentence"] == _SENTENCE
    path.write_text(_MARKER + text.replace("significant", "uncertain"), encoding="utf-8")
    assert not _render(user, answer, refs)["meta"].get("local_sentence_contexts")


@pytest.mark.parametrize("tail", [
    "a.1 Because these results differ from previous trials, we repeated the study.",
    "parameters.”2\nIn the new test, the results changed.",
    "to A.3\nWe also measured latency.",
    "Minimum 5 Maximum 21 Table 6: Results for the last model.",
    "Condition Value Setup 12 Fig. S4: The dataset.",
    "统计量 示例 图 4：条件与评估结果。",
])
def test_flattened_captions_and_footnotes_cannot_extend_a_sentence(tmp_path, monkeypatch, tail):
    sentence = _SENTENCE[:373] + " " + tail
    user, answer, refs, _ = _conversation(tmp_path, monkeypatch, sentence)
    assert not _render(user, answer, refs)["meta"].get("local_sentence_contexts")


def test_a_decimal_measurement_or_reference_in_normal_prose_is_not_a_footnote(tmp_path, monkeypatch):
    text = _SENTENCE.replace("same rate", "same rate of 2.4 Hz as in Table 9")
    user, answer, refs, _ = _conversation(tmp_path, monkeypatch, text)
    assert _render(user, answer, refs)["meta"]["local_sentence_contexts"][0]["sentence"] == text
