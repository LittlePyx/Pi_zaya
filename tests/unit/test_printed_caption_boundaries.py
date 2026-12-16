from __future__ import annotations

import pytest

from kb.converter import quality_repair
from kb.reference_index import build_reference_catalog_from_md, extract_references_map_from_md


def _candidates(monkeypatch, blocks, plain):
    data = {"blocks": [{"lines": [{"spans": [{"text": t}]} for t in block]} for block in blocks]}
    monkeypatch.setattr(quality_repair, "get_pdf_text", lambda *a: data)
    monkeypatch.setattr(quality_repair, "quality_page_text", lambda *a: plain)
    return quality_repair._pdf_page_caption_candidates(object())


def test_single_caption_start_is_not_a_second_physical_caption(monkeypatch):
    start = "Figure 5 | Measurements for several intervals. The vertical axis"
    end = "uses a logarithmic scale. (a) First. (b) Second."
    captions = _candidates(monkeypatch, [[start, end]], f"{start}\n{end}")
    assert captions == [{"fig_no": 5, "caption": start + " " + end}]

    def lookup(name, alt):
        return quality_repair._choose_pdf_caption_for_image(
            asset_name=name, alt_text=alt, captions_by_page={2: captions},
        )

    md = (f"<!-- kb_page: 2 -->\n\n![Figure](./assets/page_2_fig_2.png)\n\n"
          f"b) Values\n\n![Figure 5](./assets/page_2_fig_1.png)\n\n{start} {end}")
    assert quality_repair._inject_missing_captions(md, lookup) == (md, False)


@pytest.mark.parametrize("separator", [" |", ":", "."])
def test_compare_only_equivalent_figure_prefixes(separator):
    from kb.converter.post_processing import caption_repair_key as key

    raw = "Figure 8" + separator + " The value is −1 at 2 K."
    assert key(raw) == key("**Figure 8.** | The value is −1 at 2 K.")
    assert key(raw) != key(raw.replace("−1", "+1"))
    assert key(raw) != key(raw.replace("8", "8.1"))
    assert key(raw) != key(raw.replace("8", "8a"))


def test_keep_shorter_labels_from_other_blocks_and_distinct_plain_text(monkeypatch):
    start = "Figure 1. Accuracy at −2 degrees."
    other = start.replace("−2", "+2")
    extra = "Figure 2. Another set of intervals."
    rows = _candidates(monkeypatch, [[start, "More text."], [start]], f"{start}\n{other}\n{extra}")
    assert [r["caption"] for r in rows] == [start + " More text.", start, other, extra]


def test_no_text_blocks_still_uses_the_plain_caption(monkeypatch):
    label = "Fig. 7. Performance across six sites."
    assert _candidates(monkeypatch, [], label) == [{"fig_no": 7, "caption": label}]


_REF = "[1] A. Smith, Calibrated measurements, Journal of Statistics, 2024."
_NEXT = "[2] B. Jones, An independent study, Journal of Statistics, 2025."
_IMAGE = "![Figure 8](./assets/page_2_fig_2.png)"
_START = f"<!-- kb_page: 1 -->\n\n## References\n\n{_REF}\n\n<!-- kb_page: 2 -->\n\n"


@pytest.mark.parametrize("label", ["Figure 8. An evaluation.", "Fig. 8: Results adapted from [9] A. Jones, 2021."])
@pytest.mark.parametrize("indent", ["", "  "])
def test_adjacent_matching_figure_is_not_a_bibliography_continuation(label, indent):
    md = _START + f"![Figure 7](./assets/a.png)\n\n*Figure 7: First plot.*\n\n{indent}{_IMAGE}\n\n{indent}{label}\n\n{_NEXT}"
    assert extract_references_map_from_md(md) == {1: _REF, 2: _NEXT}
    first, second = build_reference_catalog_from_md(md)["refs"]
    assert first["reference_text"] == _REF
    assert first["page_start"] == first["page_end"] == 1
    assert second["page_start"] == 2


@pytest.mark.parametrize("prefix", ["", _IMAGE + "\n<!-- kb_page: 3 -->\n", _IMAGE + "\nA real title.\n",
                                   _IMAGE.replace("Figure 8", "Figure 81") + "\n"])
def test_figure_word_in_a_wrapped_title_remains_without_a_matching_image(prefix):
    tail = "Figure 8. A study of visual notation, 2024."
    md = _START + prefix + tail + "\n\n" + _NEXT
    assert extract_references_map_from_md(md)[1].endswith(tail)
