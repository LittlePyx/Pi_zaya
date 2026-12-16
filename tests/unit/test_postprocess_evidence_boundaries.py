from __future__ import annotations

import pytest

from kb.converter.post_processing import postprocess_markdown


@pytest.mark.parametrize("sign", ["-", "−", "+"])
def test_detached_exponent_sign_keeps_numeric_superscript(sign):
    raw = "The density is measured in km^{" + sign + "}^{12} according to earlier work ^{42}."
    value = postprocess_markdown(raw)
    assert "^{12}" in value and "[12]" not in value
    assert "[42]" in value
    assert postprocess_markdown(value) == value


def test_equally_named_panels_each_keep_their_own_caption_on_second_pass():
    caption = "**Figure 9.** Both panels show the same measurement."
    left = "![Figure](./assets/page_7_fig_1.png)"
    right = "![Figure 9](./assets/page_7_fig_2.png)"
    text = f"<!-- kb_page: 7 -->\n\n{left}\n\n{caption}\n\n10\n\n{right}\n\n{caption}\n"
    for _ in range(2):
        text = postprocess_markdown(text)
        assert text.count(caption) == 2
        assert text.index("page_7_fig_1") < text.index(caption) < text.index("page_7_fig_2") < text.rindex(caption)


def test_numbered_notes_and_attested_compound_hyphens_are_preserved():
    raw = "A scale-independent fit. The distribution is scale-\n\nindependent for most depths.\n\nWe devel-\n\n2 Here a separate note begins."
    text = postprocess_markdown(raw)
    assert text.count("scale-independent") == 2
    assert "devel-\n\n2 Here" in text
    assert "devel2" not in text
    assert "the distance" in postprocess_markdown("Calculate the\n\ndistance from these coordinates.")


@pytest.mark.parametrize("prefix", ["The range at", "**Figure 7.** The range at", "| Term |"])
def test_compatibility_normalization_preserves_letterlike_variables_and_scripts(prefix):
    original = f"{prefix} ℓ ≤ 30 in H₂O and x⁻² with a ﬁxed coefﬁcient" + (" |" if prefix.startswith("|") else ".")
    text = postprocess_markdown(original)
    assert "ℓ ≤ 30 in H₂O and x⁻² with a fixed coefficient" in text
    assert postprocess_markdown(text) == text


def test_signed_unicode_exponents_and_charges_stay_distinct_from_paper_numbers():
    raw = "We fit ℓ² and 10⁺¹² and checked Ca²⁺, SO₄²⁻ as reported in previous work²⁵."
    result = postprocess_markdown(raw)
    assert "ℓ² and 10⁺¹² and checked Ca²⁺, SO₄²⁻" in result
    assert "[25]" in result
    assert postprocess_markdown(result) == result


@pytest.mark.parametrize("spacing", [" ", "\n", "\n\n"])
@pytest.mark.parametrize("word", ["and", "or"])
def test_suspended_hyphens_are_not_broken_words(spacing, word):
    original = f"We compare the low-{spacing}{word} high-multipole results with the previ- ous model."
    text = postprocess_markdown(original)
    assert f"low- {word} high-multipole" in text and "previous model" in text
    assert postprocess_markdown(text) == text


@pytest.mark.parametrize("metadata", [True, False])
def test_shared_caption_is_injected_once_per_page_and_existing_panel_text_is_untouched(tmp_path, monkeypatch, metadata):
    from kb.converter import quality_repair as qr

    caption = "**Figure 8.** | A ﬁxed off- set of −2 at ℓ = 30."
    existing = "**Figure 8.** A fixed offset of −2 at ℓ = 30."
    other = existing.replace("−2", "+2")
    first = "![Figure](./assets/page_1_fig_1.png)"
    second = "![Figure 8](./assets/page_1_fig_2.png)"
    source = (f"<!-- kb_page: 1 -->\n\n{first}\n\n{second}\n\n{existing}\n\n{other}\n\n"
              f"<!-- kb_page: 2 -->\n\n{first.replace('page_1', 'page_2')}\n\n{second.replace('page_1', 'page_2')}")
    if metadata:
        monkeypatch.setattr(qr, "_load_figure_metadata_captions", lambda _: {
            f"page_{page}_fig_{i}.png": caption for i in (1, 2) for page in (1, 2)
        })
        inject = qr._inject_figure_metadata_captions
    else:
        monkeypatch.setattr(qr, "_load_pdf_text_captions_by_page", lambda _: {1: [], 2: []})
        monkeypatch.setattr(qr, "_choose_pdf_caption_for_image", lambda **kw: caption)
        inject = qr._inject_pdf_text_captions
    path = tmp_path / "output.md"
    result, changed = inject(path, source)
    assert changed and result.count(caption) == 1
    assert result.split("<!-- kb_page: 2 -->")[0] == source.split("<!-- kb_page: 2 -->")[0]
    assert inject(path, result) == (result, False)
    # A distinct sign on the same page still warrants the missing caption.
    assert caption in inject(path, source.split("<!-- kb_page: 2 -->")[0].replace(existing, other))[0]


@pytest.mark.parametrize("symbol", ["ℓ", "ℝ", "ℂ"])
def test_letterlike_axes_stay_in_the_crop_without_altering_the_published_text(symbol):
    fitz = pytest.importorskip("fitz")
    from kb.converter.pipeline import PDFConverter
    from kb.converter.text_utils import _normalize_text

    converter = PDFConverter.__new__(PDFConverter)
    bounds = fitz.Rect(80, 90, 370, 320)
    crop = converter._expanded_visual_crop_rect(
        rect=bounds, page_w=600, page_h=840, is_full_width=False,
        line_boxes=[
            (fitz.Rect(200, 348, 210, 360), symbol),
            (fitz.Rect(70, 385, 530, 397), "The next paragraph must stay outside the chart."),
        ],
    )
    assert 360 <= crop.y1 < 385
    assert _normalize_text(symbol) == symbol
