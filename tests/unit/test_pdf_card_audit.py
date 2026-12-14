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
