from __future__ import annotations

import pytest

from tools.research_qa.audit_numbered_equations import _passed, _score


@pytest.mark.parametrize("change", ["none", "sha", "page", "slot", "claim", "tag", "raw", "action", "owner"])
def test_verified_navigation_is_separate_from_verbatim_support(change):
    paths = {"one": "one.md", "two": "two.md"}
    claim = "x = 11.2 ± 0.3 ms (95 %, test) (2a)"
    owners = {"one": dict(page=4, quote="", anchor="eq_2", sha256="1"*64),
              "two": dict(page=7, quote=claim)}
    line = "- **one** · Equation (2a) · page 4 · source image"
    answer = f"{line}\n- **two** — {claim} [2].\nSeveral papers use this equation number."
    slot = dict(candidate_hits=[1], source_path="one.md", page_start=4, page_end=4, image_sha256="1"*64,
                equation_tag="2a", claim_type="formula_location_claim", cite_policy="locate_only",
                evidence_quote="", anchor_id="eq_2", block_id="block_a")
    measured = dict(candidate_hits=[2], source_path="two.md", page_start=7, page_end=7, evidence_quote=claim)
    link = dict(slot=1, line=line, tag="2a", page=4)
    card = dict(answer_hit_num=2, source_path="two.md", page_start=7, page_end=7, reader_evidence_quote=claim)
    if change == "sha":
        slot["image_sha256"] = "2"*64
    elif change == "page":
        slot["page_start"] = 5
    elif change == "slot":
        link["slot"] = 2
    elif change == "claim":
        slot["evidence_quote"] = "invented"
    elif change == "tag":
        link["tag"] = "2"
    elif change == "raw":
        card["reader_evidence_quote"] = claim.replace("11.2", "12.2")
    elif change == "action":
        link["line"] = "replaced"
    elif change == "owner":
        card["source_path"] = paths["one"]
    packet = dict(answer_markdown=answer, rendered_body=answer, cite_details=[card])
    meta = {"answer_quality": {"citation_plan": {"slots": [slot, measured]}},
            "paper_guide_contracts": {"render_packet": packet}, "local_equation_locations": [link]}
    row = _score(meta, answer, "2a", owners, paths, "")
    assert _passed(row) is (change == "none")
    assert not set(row["images"]).intersection(row["quotes"])
