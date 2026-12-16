from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.research_qa import audit_pdf_glyphs as audit


@pytest.fixture
def saved(tmp_path, monkeypatch):
    import kb.evidence_precision

    monkeypatch.setattr(kb.evidence_precision, "cited_passage", lambda hit: hit["text"])
    quote = "Printed loss and training time."
    meta = {"source_path": str(tmp_path / "paper" / "paper.md"), "page_start": 3}
    card = dict(meta, answer_hit_num=1, reader_evidence_quote=quote)
    packet = {"cite_details": [card]}
    messages = {"messages": [{"meta": {"paper_guide_contracts": {"render_packet": packet}}}]}
    body = {"available": True, "pdf_name": "paper.pdf", "page": 3, "highlight_match_kind": "passage",
            "highlight_boxes": [{"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]}
    client = Mock()

    def run():
        client.get.side_effect = [Mock(**{"json.return_value": d}) for d in (messages, body)]
        return audit.check_cards(client, "example", [{"text": quote, "meta": meta}], tmp_path)[0]

    centers = Mock(return_value={"alphanumeric": 26, "digits": 0})
    monkeypatch.setattr(audit, "check_centers", centers)
    return SimpleNamespace(run=run, body=body, centers=centers, card=card, client=client)


def test_card_audit_requires_both_full_status_and_precise_centres(saved, tmp_path):
    assert saved.run()["verified"]
    saved.centers.assert_called_once_with(tmp_path / "paper.pdf", 3, saved.card["reader_evidence_quote"],
                                          [[0.1, 0.2, 0.3, 0.4]])
    assert saved.client.get.call_args.kwargs["params"]["highlight_text"] == saved.card["reader_evidence_quote"]
    saved.centers.side_effect = audit.IncompleteSelection()
    with pytest.raises(audit.IncompleteSelection):
        saved.run()
    saved.centers.side_effect = audit.NoUniquePassage()
    assert saved.run()["reason"] == "no_unique_sequence"
    saved.body["highlight_match_kind"] = "partial"
    saved.centers.side_effect = None
    assert not saved.run()["verified"]
    saved.centers.side_effect = audit.IncompleteSelection()
    assert saved.run()["reason"] == "incomplete"
    saved.centers.side_effect = ValueError("bad geometry")
    with pytest.raises(ValueError, match="bad geometry"):
        saved.run()


@pytest.mark.parametrize("field", ["pdf_name", "page", "highlight_match_kind", "highlight_boxes", "available"])
def test_card_audit_detects_wrong_source_page_or_inconsistent_box_status(saved, field):
    saved.body[field] = [] if field == "highlight_boxes" else None
    with pytest.raises(ValueError):
        saved.run()
    saved.centers.assert_not_called()


@pytest.mark.parametrize("field", ["reader_evidence_quote", "page_start", "source_path", "answer_hit_num"])
def test_card_audit_uses_saved_reader_quote_and_candidate(saved, field):
    saved.card[field] = 0 if field == "answer_hit_num" else "different"
    with pytest.raises(ValueError):
        saved.run()
    saved.centers.assert_not_called()


def test_independent_script_check_includes_signs_commas_and_case():
    # The letter/digit stream alone is the same in every negative example.
    source = "Bmin,i=10−3"
    glyphs = [(c, ((i+.5)/12, .5), 32 if 1 <= i <= 5 else 26 if i >= 9 else 30,
               7 if 1 <= i <= 5 or i >= 9 else 10) for i, c in enumerate(source)]
    boxes = [[0, 0, 1, 1]]
    text = "$B_{min,i}$ = $10^{-3}$"
    report = audit._verify_scripts(text, 0, glyphs, boxes)
    assert report == {"superscripts": 1, "subscripts": 1, "script_glyphs": 7, "min_shift_mpt": 2000, "max_shift_mpt": 4000}
    for bad in [text.replace("-", "+"), text.replace("B", "b"), text.replace(",", "")]:
        with pytest.raises(audit.IncompleteSelection):
            audit._verify_scripts(bad, 0, glyphs, boxes)
    for i in (4, 9):
        with pytest.raises(audit.IncompleteSelection, match="outside"):
            audit._verify_scripts(text, 0, glyphs, [[0, 0, i/12, 1], [(i+1)/12, 0, (11-i)/12, 1]])
        broken = glyphs.copy()
        broken[i] = (*glyphs[i][:2], 30, 10)
        with pytest.raises(audit.IncompleteSelection, match="direction"):
            audit._verify_scripts(text, 0, broken, boxes)


def test_audit_checks_ligatures_stacked_scripts_units_and_operator_ink():
    source = "PNeﬀΩEFT0Mpc−1"
    shifts = [0, 0, 2, 2, 0, -3, -3, -3, 2, 0, 0, 0, -4, -4]
    glyphs = [(c, ((i+.5)/14, .5), 30 + shift, 7 if shift else 10)
              for i, (c, shift) in enumerate(zip(source, shifts))]
    boxes = [[0, 0, 1, 1]]
    text = r"$\sum$ $N_{eff}$ $\Omega^{EFT}_{0}$ $Mpc^{-1}$"
    with pytest.raises(audit.IncompleteSelection, match="summation"):
        audit._verify_scripts(text, 0, glyphs, boxes)
    result = audit._verify_scripts(text, 0, glyphs, boxes, operators={0})
    assert (result["superscripts"], result["subscripts"], result["script_glyphs"]) == (2, 2, 8)
    assert result["summations"] == 1
    for bad in (text.replace("^{EFT}_{0}", "^{EFT}_{1}"), text.replace("-1", "+1"),
                text.replace("eff", "Eff"), text.replace("_{eff}", "^{eff}")):
        with pytest.raises(audit.IncompleteSelection):
            audit._verify_scripts(bad, 0, glyphs, boxes, operators={0})


def test_stacked_comparison_needs_both_marks_in_the_right_order():
    glyphs = [(v, ((i if i < 2 else i-1)/5, .5), y, 10)
              for i, (v, y) in enumerate(zip("X>∼1", (30, 28, 32, 30)))]
    boxes = [[0, 0, 1, 1]]
    assert audit._verify_scripts(r"X $\gtrsim$ 1", 0, glyphs, boxes) == {"stacked_comparisons": 1}
    with pytest.raises(audit.IncompleteSelection, match="direction"):
        audit._verify_scripts(r"X $\lesssim$ 1", 0, glyphs, boxes)
    glyphs[2] = ("∼", (.4, .5), 32, 10)
    with pytest.raises(audit.IncompleteSelection, match="Side-by-side"):
        audit._verify_scripts(r"X $\gtrsim$ 1", 0, glyphs, boxes)


@pytest.mark.parametrize("spelling", ["Fig.", "FIG."])
def test_reader_checks_the_physical_caption_abbreviation(tmp_path, spelling):
    import fitz

    from kb.pdf_passage_geometry import passage_geometry

    path = tmp_path / "caption.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((20, 45), f"{spelling} 8. A result with a small uncertainty.")
        doc.save(path)
        quote = "**Figure 8.** A result with a small uncertainty."
        kind, boxes = passage_geometry(page, quote)
        assert kind == "passage"
        assert audit.check_centers(path, 1, quote, [[b[c] for c in "xywh"] for b in boxes])["digits"] == 1
        assert passage_geometry(page, quote.replace("8", "9")) == ("none", [])
        assert passage_geometry(page, quote.replace("Figure", "Table")) == ("none", [])


def test_audit_keeps_the_printed_parentheses_and_both_error_directions():
    upper = "+(0.003)0.01"
    lower = "−(0.002)0.02"
    source = "7.12" + upper + lower
    shifts = [0]*4 + [-4]*len(upper) + [3]*len(lower)
    glyphs = [(c, ((i+.5)/len(source), .5), 30 + shift, 7 if shift else 10)
              for i, (c, shift) in enumerate(zip(source, shifts))]
    quote = "$7.12^{+(0.003)0.01}_{-(0.002)0.02}$"
    report = audit._verify_scripts(quote, 0, glyphs, [[0, 0, 1, 1]])
    assert report["script_glyphs"] == len(upper) + len(lower)
    for wrong in (quote.replace("0.003", "0.004"), quote.replace("+", "-")):
        with pytest.raises(audit.IncompleteSelection):
            audit._verify_scripts(wrong, 0, glyphs, [[0, 0, 1, 1]])
