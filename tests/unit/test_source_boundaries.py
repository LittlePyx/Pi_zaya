from __future__ import annotations

import re

import pytest

from kb import evidence_precision as evidence
from kb.chunking import chunk_markdown
from kb.converter.prose_fidelity import repair_prose_fidelity
from kb.figure_subpanels_and_visual_tags import lookup_visual_figure_hits_for_query, record_visual_figure_tags
from kb.library_dual_anchor import _inject_cached_visual_figure_anchors


def _rows(md, **opts):
    return [(r["text"], r["meta"]["page_start"], r["meta"]["page_end"]) for r in chunk_markdown(md, "x.md", **opts)]


def test_only_unfinished_sentence_gets_two_pages():
    left = "The camera is shown in Fig. 2. [1] The detector operates at high"
    right = "temperature, as shown in Fig. 3.\nAnother sentence. A third one."
    md = "<!-- kb_page: 1 -->\n" + left + "\n\n<!-- kb_page: 2 -->\n\n" + right
    out, changed = repair_prose_fidelity(md)
    assert changed
    assert re.findall(r"<!-- kb_page: \d+ -->", out) == ["<!-- kb_page: 1 -->", "<!-- kb_page: 2 -->"]
    assert _rows(out) == [
        ("The camera is shown in Fig. 2. [1]", 1, 1),
        ("The detector operates at high temperature, as shown in Fig. 3.", 1, 2),
        ("Another sentence. A third one.", 2, 2),
    ]
    assert repair_prose_fidelity(out) == (out, False)


def test_chain_and_long_or_unreliable_boundary():
    md = "<!-- kb_page: 6 -->\nThe new device is wavelength-\n<!-- kb_page: 7 -->\ndependent. It also has a second\n<!-- kb_page: 8 -->\nmode. Done."
    assert _rows(md) == [
        ("The new device is wavelength-dependent.", 6, 7),
        ("It also has a second mode.", 7, 8),
        ("Done.", 8, 8),
    ]
    for text in (
        "<!-- kb_page: 1 -->\nThe sample and the sensor\n<!-- kb_page: 2 -->\nand the sensor is active.",
        "<!-- kb_page: 1 -->\n~~~txt\nThe sample has a new\n<!-- kb_page: 2 -->\nproperty.\n~~~",
        "<!-- kb_page: 1 -->\nThe sample has a new\n<!-- kb_page: 2 -->\nproperty " + "part " * 310,
        "<!-- kb_page: 1 -->\n# 参考文献\nThe sample has a new\n<!-- kb_page: 2 -->\nproperty.",
    ):
        assert all(start == end for _, start, end in _rows(text))


def test_protect_identifiers_and_subtraction_without_exponent_context():
    plain = r"score = 10-4. range 10-4 s. H2O.pdf, CO2.png, reports/CO2.csv and CO2@example.com."
    assert repair_prose_fidelity(plain) == (plain, False)
    out, _ = repair_prose_fidelity(plain + " 1.8 × 10−4 M of H2O.")
    assert out == plain + r" 1.8 × $10^{-4}$ M of $\mathrm{H_{2}O}$."
    assert repair_prose_fidelity(out) == (out, False)


def _hit(text, path="a/Optics.en.md"):
    return {"text": text, "meta": {"source_path": path}}


@pytest.mark.parametrize(("pointer", "caption"), [
    ("Fig. S3", "Fig. S3"), ("Fig. S3", "Supplementary Figure 3"),
    ("Supplementary Table 3", "Table S3"), ("Supplemental Note 3", "Note 3"),
])
def test_companion_caption_not_inline_or_wrong_number(monkeypatch, tmp_path, pointer, caption):
    main = _hit("See " + pointer)
    other = "b/Optics-SI.en.md"
    target = _hit("## " + caption + ". Original data.", other)
    rows = [_hit("Fig. 3. A different panel.", other), _hit("See " + caption + " for details.", other),
            _hit(caption + "0. Wrong number.", other), _hit("Table 3. Main table.", other)]
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda root: rows)
    assert evidence.supplement_hits([main], tmp_path) == [main]
    rows.append(target)
    linked = evidence.supplement_hits([main], tmp_path)
    assert [h["text"] for h in linked] == [main["text"], target["text"]]
    assert evidence.supplement_hits([main], tmp_path, [other]) == [main]
    assert evidence.supplement_hits([main], tmp_path, []) == [main]
    rows.append(_hit("Another study.", "other/Optics.en.md"))
    assert evidence.supplement_hits([main], tmp_path) == [main]
    assert evidence.supplement_hits([main], tmp_path, ["a/Optics.en.md", other]) == linked
    rows.append(_hit(caption + ". A second caption.", other))
    assert evidence.supplement_hits([main], tmp_path, ["a/Optics.en.md", other]) == [main]


def test_visual_tags_do_not_collide_or_leave_selected_source(tmp_path):
    a = tmp_path / "a" / "lens.en.md"
    b = tmp_path / "b" / "lens.en.md"
    a.parent.mkdir()
    b.parent.mkdir()
    for paper, figure, label, text in (
        (a, 2, "Fig. 2", "lens response"),
        (a, 2, "Fig. S2", "supplementary lens contrast"),
        (a, 3, "Fig. 3", "lens response saturation"),
        (b, 2, "Fig. 2", "lens response saturation contrast"),
    ):
        record_visual_figure_tags(tmp_path, source_path=str(paper), figure_num=figure,
                                  figure_label=label, page=1, caption=text, analysis="")
    query = "Fig. 2 lens response saturation contrast"
    found = lookup_visual_figure_hits_for_query(tmp_path, prompt=query, scoped_source_path=str(a))
    assert [hit["caption"] for hit in found] == ["lens response"]
    assert not lookup_visual_figure_hits_for_query(tmp_path, prompt=query, allowed_source_paths=set())
    assert not lookup_visual_figure_hits_for_query(tmp_path, prompt=query, scoped_source_path=str(a.parent / "lens"))
    enriched = _inject_cached_visual_figure_anchors([_hit("Abstract", str(a))], query)
    assert enriched[0]["text"] == "lens response"
    assert enriched[0]["meta"]["source_path"] == str(a)
    supp = lookup_visual_figure_hits_for_query(tmp_path, prompt="Fig. S2 lens", scoped_source_path=str(a))
    assert [hit["caption"] for hit in supp] == ["supplementary lens contrast"]


def test_linking_supplements_cannot_reintroduce_quarantined_pages_or_temporary_files(monkeypatch, tmp_path):
    main = _hit("See Fig. S3")
    broken = _hit("Fig. S3. Unverified values.", "a/Optics-SI.en.md")
    broken["meta"]["evidence_ready"] = False
    temp = _hit("Fig. S3. Temporary export.", "tmp_incoming/Optics-SI.en.md")
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda _: [broken, temp])
    assert evidence.supplement_hits([main], tmp_path) == [main]
    assert evidence.supplement_hits([main], tmp_path, ["a/Optics.en.md", "a/Optics-SI.en.md"]) == [main]
    broken["meta"]["evidence_ready"] = True
    assert evidence.supplement_hits([main], tmp_path)[1]["text"] == broken["text"]
    main["meta"]["evidence_ready"] = False
    assert evidence.supplement_hits([main], tmp_path) == [main]
