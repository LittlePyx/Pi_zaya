from __future__ import annotations

from copy import deepcopy
import hashlib

from PIL import Image
import pytest

from api.chat_render import enrich_messages_with_reference_render
from api.local_evidence_render import build_local_evidence_system_a_plan
from kb.agent.tools import _fallback_grounded_answer
from kb.chunking import chunk_markdown
from kb.equation_images import PrintedEquation
from kb.numbered_estimates import requested_estimates
from kb.retriever import BM25Retriever


def _conversation(tmp_path, monkeypatch, *, mixed=False, zh=False):
    monkeypatch.setenv("KB_MD_DIR", str(tmp_path))
    monkeypatch.setattr("api.deps.load_prefs", lambda: {})
    path = tmp_path / "Observations.md"
    item = PrintedEquation(7, "14b", "page_7_eq_1.png")
    body = "<!-- kb_page: 7 -->\n\n# Results\n\n" + item.markdown()
    path.write_text(body, encoding="utf-8")
    png = tmp_path / "assets" / item.asset
    png.parent.mkdir()
    Image.new("RGB", (270, 40), "grey").save(png)
    chunks = chunk_markdown(body, str(path))
    if mixed:
        chunks.extend(chunk_markdown("<!-- kb_page: 3 -->\n\n$x$ = 12.6 ± 0.8 eV (95 %, filter). (14b)",
                                     str(tmp_path / "Energy.md")))
    prompt = "请定位式（14b）。" if zh else "Where is Equation (14b)?"
    hits = requested_estimates(prompt, BM25Retriever(chunks), [], 6, source_paths=[], selection=[])
    assert len(hits) == (2 if mixed else 1)
    numbered, plan, paths = build_local_evidence_system_a_plan(hits)
    refs = {"hits": numbered, "prompt": prompt, "prompt_sig": hashlib.sha1(prompt.encode()).hexdigest()[:16]}
    user = {"id": 17, "role": "user", "content": prompt}
    answer = {"role": "assistant", "id": 18, "content": _fallback_grounded_answer(prompt, hits), "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 17, "local_equation_locations": [{"slot": 900}],
        "canonical_hit_paths": paths, "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    return user, answer, refs, path, png


def _render(user, answer, refs, *, packet=True):
    before = deepcopy((user, answer, refs))
    rendered = enrich_messages_with_reference_render([user, answer], {17: refs}, conv_id="sample",
                                                       render_packet_only=packet)[-1]
    assert before == (user, answer, refs)
    return rendered


@pytest.mark.parametrize("zh,mixed,packet", [(True, False, True), (False, False, False), (False, True, True)])
def test_image_is_a_reader_target_without_claim_card_or_synthetic_quotation(tmp_path, monkeypatch, zh, mixed, packet):
    user, answer, refs, path, _ = _conversation(tmp_path, monkeypatch, mixed=mixed, zh=zh)
    result = _render(user, answer, refs, packet=packet)
    meta = result["meta"]
    link, = meta["local_equation_locations"]
    assert link["page"] == 7 and link["tag"] == "14b" and link["line"] in result["content"]
    slot = meta["answer_quality"]["citation_plan"]["slots"][link["slot"]-1]
    assert slot["anchor_kind"] == "equation" and slot["anchor_id"] and slot["block_id"]
    assert slot["source_path"] == str(path) and slot["claim_type"] == "formula_location_claim"
    assert slot["cite_policy"] == "locate_only" and not slot["evidence_quote"]
    packet = meta["paper_guide_contracts"]["render_packet"]
    assert len(packet["cite_details"]) == int(mixed)
    assert "is preserved as" not in str(packet) and link["line"] in packet["rendered_body"]
    assert not any(card["source_path"] == str(path) for card in packet["cite_details"])


@pytest.mark.parametrize("change", ["body", "slot", "image", "removed", "source", "wrong_page",
                                    "prompt", "empty_prompt", "previous", "marker", "outside", "unavailable", "asset", "corrupt", "moved"])
def test_moved_replaced_or_edited_images_have_no_reader_action(tmp_path, monkeypatch, change):
    user, answer, refs, path, png = _conversation(tmp_path, monkeypatch)
    first = _render(user, answer, refs)
    assert len(first["meta"]["local_equation_locations"]) == 1
    meta = answer["meta"]
    slot = meta["answer_quality"]["citation_plan"]["slots"][0]
    hit = refs["hits"][0]
    if change == "body":
        answer["content"] = answer["content"].replace("page 7", "page 8")
    elif change == "slot":
        slot["anchor_id"] = "eq_00099"
    elif change == "image":
        Image.new("RGB", (270, 40), "red").save(png)
    elif change == "removed":
        png.unlink()
    elif change == "source":
        meta["canonical_hit_paths"] = [str(path.with_name("other.md"))]
    elif change == "wrong_page":
        hit["meta"]["page_end"] = 8
    elif change == "prompt":
        refs["prompt_sig"] = "0" * 16
    elif change == "empty_prompt":
        refs.update(prompt="", prompt_sig=hashlib.sha1(b"").hexdigest()[:16])
    elif change == "previous":
        user["content"] = "Where is Equation (14a)?"
    elif change == "marker":
        path.write_text(path.read_text(encoding="utf-8").replace("(14b)", "(14a)"), encoding="utf-8")
    elif change == "outside":
        monkeypatch.setenv("KB_MD_DIR", str(tmp_path / "elsewhere"))
    elif change == "unavailable":
        meta["answer_quality"]["has_hits"] = False
    elif change == "corrupt":
        png.write_bytes(b"not a png")
    elif change == "moved":
        raw = path.read_text(encoding="utf-8")
        path.write_text(raw.replace("kb_page: 7", "kb_page: 8"), encoding="utf-8")
    elif change == "asset":
        hit["meta"]["asset_name"] = "page_7_eq_2.png"
    updated = _render(user, answer, refs)
    assert not updated["meta"].get("local_equation_locations")
    if change == "unavailable":
        assert not updated["meta"].get("paper_guide_contracts") and not updated.get("cite_details")
    else:
        assert not updated["meta"]["paper_guide_contracts"]["render_packet"]["cite_details"]


def test_a_missing_crop_does_not_disable_an_independent_paper(tmp_path, monkeypatch):
    user, answer, refs, path, picture = _conversation(tmp_path, monkeypatch)
    other = tmp_path / "other" / "Different.md"
    other.parent.mkdir()
    other.write_bytes(path.read_bytes())
    duplicate = other.parent / "assets" / picture.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(picture.read_bytes())
    hits = refs["hits"] + deepcopy(refs["hits"])
    hits[-1]["meta"]["source_path"] = str(other)
    refs["hits"], plan, paths = build_local_evidence_system_a_plan(hits)
    answer["meta"]["answer_quality"]["citation_plan"] = plan
    answer["meta"]["canonical_hit_paths"] = paths
    answer["content"] = _fallback_grounded_answer(user["content"], hits)
    before = _render(user, answer, refs)
    assert [r["slot"] for r in before["meta"]["local_equation_locations"]] == [1, 2]
    duplicate.unlink()
    result = _render(user, answer, refs)
    assert [r["slot"] for r in result["meta"]["local_equation_locations"]] == [1]
    assert not result["meta"]["paper_guide_contracts"]["render_packet"]["cite_details"]
