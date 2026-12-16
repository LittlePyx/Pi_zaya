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
