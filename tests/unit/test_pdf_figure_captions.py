from __future__ import annotations

import fitz
import pytest

from kb.converter.page_image_markdown import cleanup_page_local_image_markdown
from kb.converter.pdf_figure_captions import collapse_pdf_caption_copies
from kb.converter.post_processing import postprocess_markdown


BODY = "Normalized errors over 12 steps at 4.5 hours. Each line represents a separate comparison."
SOURCE = "Figure 12 | " + BODY
MARKER = "<!-- kb_page: 2 -->"
OWNER = "![Figure 12](./assets/page_2_fig_2.png)"
PANEL = "![Figure](./assets/page_2_fig_1.png)"
CAPTION = "**Figure 12.** " + BODY
COPY = "**Figure 12.** | " + BODY
OTHER = "Errors at 12 steps were larger than at 6 steps."
GIVEN = "\n\n".join([MARKER, PANEL, COPY, OWNER, CAPTION, OTHER, CAPTION])
EXPECTED = "\n\n".join([MARKER, PANEL, OWNER, CAPTION, OTHER])


def _convert(text: str, source: str = SOURCE) -> str:
    with fitz.open() as doc:
        doc.new_page().insert_text((50, 60), SOURCE, fontsize=8)
        page = doc.new_page()
        assert page.insert_textbox((50, 60, 270, 450), source, fontsize=9) > 0
        return collapse_pdf_caption_copies(text, doc)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_one_printed_caption_keeps_all_panels_page_markers_and_text(newline):
    prefix = "<!-- kb_page: 1 -->\n\n" + CAPTION + "\n\n"
    suffix = "\n\n<!-- kb_page: 3 -->\n\nTail\n"
    text = (prefix + GIVEN + suffix).replace("\n", newline)
    expected = (prefix + EXPECTED + suffix).replace("\n", newline)
    assert _convert(text) == expected
    assert _convert(expected) == expected


@pytest.mark.parametrize("source", [
    SOURCE + "\n" + SOURCE,
    SOURCE.replace("12 steps", "10 steps"),
    SOURCE.replace("4.5", "45"),
    SOURCE.replace("4.5", "-4.5"),
    SOURCE.replace("Figure 12", "Figure 112"),
    SOURCE.replace("Figure 12", "Table 12"),
    SOURCE.replace(" |", ""),
    "Only the first page contains the caption.",
])
def test_physical_label_and_body_must_be_unique_and_literal(source):
    assert _convert(GIVEN, source) == GIVEN


@pytest.mark.parametrize("text", [
    GIVEN.replace(MARKER, ""), GIVEN + "\n\n" + MARKER,
    GIVEN.replace(MARKER, "<!-- kb_page: 4 -->"),
    GIVEN.replace(PANEL, OWNER), GIVEN.replace(OWNER, PANEL),
    GIVEN.replace(OWNER, OWNER.replace("page_2", "page_1")),
    GIVEN.replace(OWNER, OWNER + "\n\nAnother paragraph."),
    GIVEN.replace(COPY, COPY.replace("4.5", "4.6")),
    GIVEN.replace(COPY, COPY.replace("Normalized", "normalized")),
    GIVEN.replace(COPY, COPY + "\nA second line."),
    GIVEN.replace(OTHER, "~~~\n" + OTHER + "\n~~~"),
    "$$\n" + GIVEN + "\n$$",
    "~~~md\n" + GIVEN + "\n~~~",
])
def test_ambiguous_ownership_variants_or_protected_blocks_are_not_deleted(text):
    assert _convert(text) == text


def test_unavailable_page_text_preserves_the_input():
    with fitz.open() as doc:
        doc.new_page()
    assert collapse_pdf_caption_copies(GIVEN, doc) == GIVEN


def test_only_the_printed_word_boundaries_can_survive_font_spacing_duplicates():
    extra_spaces = GIVEN.replace(COPY, COPY.replace("Normalized", "Norm alized"))
    assert _convert(extra_spaces) == EXPECTED
    wrong_owner = GIVEN.replace(OWNER + "\n\n" + CAPTION, OWNER + "\n\n" + CAPTION.replace("Normalized", "Norm alized"))
    assert _convert(wrong_owner) == wrong_owner


@pytest.mark.parametrize(("before", "after"), [("12 steps", "1 2 steps"), ("4.5", "4 .5"), ("4.5", "4. 5")])
def test_compact_digits_cannot_override_different_measurements(before, after):
    md = GIVEN.replace(COPY, COPY.replace(before, after))
    assert _convert(md) == md


def test_compare_an_interrupted_line_only_against_a_whole_printed_caption():
    body = "Rendered local differences between experimental values and their paired controls."
    caption = "**Figure 12.** " + body
    lead = caption.partition(" and their")[0]
    md = "\n\n".join([MARKER, PANEL, lead, OWNER, caption])
    expected = "\n\n".join([MARKER, PANEL, OWNER, caption])
    source = "Fig. 12. Rendered local differences between experi-\nmental values and their paired controls."
    assert _convert(md, source) == expected
    assert _convert(md, source.replace("paired", "unpaired")) == md
    assert _convert(md, source + "\n" + lead.partition(".** ")[2]) == md


def test_a_caption_prefix_ending_at_a_sentence_is_not_a_clipped_line():
    md = GIVEN.replace(COPY, COPY.partition(" Each")[0])
    assert _convert(md) == md


def test_a_display_formula_elsewhere_on_the_page_preserves_its_own_lines():
    formula = "$$\n" + COPY + "\n$$"
    assert _convert(GIVEN + "\n\n" + formula) == EXPECTED + "\n\n" + formula


@pytest.mark.parametrize("kind", ["Figure", "Table"])
@pytest.mark.parametrize(("first", "second"), [
    ("4.5 mV", "4.5 MV"),
    ("4.5 kV", "-4.5 kV"),
    ("air", "water"),
    ("air", "air. Only the second comparison was retained"),
])
def test_similar_captions_with_different_measurements_or_conditions_survive(kind, first, second):
    label = f"**{kind} 12.**"
    caption = label + " Measured sensitivity at fixed temperature for the control group in "
    md = "\n\n".join([MARKER, caption + first + ".", caption + second + "."])
    output = postprocess_markdown(cleanup_page_local_image_markdown(md, page_index=1))
    assert output.count(label) == 2
    assert first + "." in output and second + "." in output


def test_identical_caption_on_next_page_is_still_needed_on_that_page():
    md = "\n\n".join(["<!-- kb_page: 1 -->", CAPTION, MARKER, CAPTION])
    output = postprocess_markdown(cleanup_page_local_image_markdown(md, page_index=0))
    before, after = output.split(MARKER)
    assert CAPTION in before and CAPTION in after


@pytest.mark.parametrize(("first", "second"), [("> 3", "3"), ("x_1", "x1"), ("(A)", "A")])
def test_page_cleanup_does_not_erase_symbols_for_comparison(first, second):
    caption = "**Figure 5.** Response at "
    md = "\n\n".join([caption + first, caption + second])
    assert cleanup_page_local_image_markdown(md, page_index=1) == md


def test_source_confirms_shared_hyphen_before_removing_a_duplicate_caption():
    from kb.converter.pdf_figure_captions import finalize_pdf_prose

    raw = "Figure 12: Comparison of the low- and high-frequency responses / down- or upsampling at 8 kHz."
    printed = "**Figure 12.** " + raw.split(": ")[1]
    corrupted = printed.replace("low- and", "lowand").replace("down- or", "downor")
    extra = corrupted.replace("responses", "re sponses")
    md = "\r\n\r\n".join([MARKER, OWNER, corrupted, extra, OTHER])
    expected = "\r\n\r\n".join([MARKER, OWNER, printed, OTHER])
    with fitz.open() as doc:
        doc.new_page()
        doc.new_page().insert_text((30, 40), raw, fontsize=8)
        assert finalize_pdf_prose(md, doc) == expected
        assert finalize_pdf_prose(expected, doc) == expected
        changed = finalize_pdf_prose(md.replace(extra, extra.replace("8 kHz", "18 kHz")), doc)
        assert changed.count("**Figure 12.**") == 2 and "18 kHz" in changed
        wrong_page = md.replace(MARKER, "<!-- kb_page: 1 -->").replace("page_2", "page_1")
        assert finalize_pdf_prose(wrong_page, doc) == wrong_page


def test_suspended_compound_requires_page_proof_and_leaves_code_links_and_numbers_alone():
    from kb.converter.pdf_figure_captions import finalize_pdf_prose

    before = "Measured the shortand long-term response of 23 runs."
    after = before.replace("shortand", "short- and")
    protected = ["shortand different words", "pre-shortand long-term", "shortand 23", "$shortand long-term$",
                 "[shortand long-term]", "[shortand long-term](link)", "    " + before, "http://a.org/" + before, "| shortand long-term |", "~~~py\n" + before + "\n~~~",
                 "\x60shortand long-term\x60", "$$\n" + before + "\n$$"]
    suffix = "\n\n" + "\n\n".join(protected)
    md = MARKER + "\n" + before
    for source, want in [(after, after), (after.replace("- and", "-\nand"), before),
                         (after + "\n" + before, before), (after.replace("long", "wrong"), before)]:
        with fitz.open() as doc:
            doc.new_page()
            doc.new_page().insert_text((25, 40), source, fontsize=8)
            assert finalize_pdf_prose(md + suffix, doc) == MARKER + "\n" + want + suffix
            refs = "[Author et al., 2021] "
            assert finalize_pdf_prose(MARKER + "\n" + refs + before, doc) == MARKER + "\n" + refs + want
            assert finalize_pdf_prose(md + "\n" + md, doc) == md + "\n" + md
            assert finalize_pdf_prose("~~~\n" + md + "\n~~~", doc) == "~~~\n" + md + "\n~~~"


def test_requested_prose_repair_for_old_output_verifies_original_without_updating_files(tmp_path):
    from kb.converter.quality_repair import repair_markdown_text

    pdf = tmp_path / "source.pdf"
    md = tmp_path / "output.md"
    before = "The shortand long-term forecasts use the same observations."
    after = before.replace("shortand", "short- and")
    prefix = "<!-- kb_page: 1 -->\n\n" + (OTHER + " ") * 9 + "\n\n"
    old = prefix + GIVEN + "\n\n" + before
    md.write_text(old, encoding="utf-8")
    with fitz.open() as doc:
        doc.new_page()
        page = doc.new_page()
        page.insert_text((30, 50), SOURCE + "\n" + after, fontsize=8)
        doc.save(pdf)

    def repair(text, source):
        return repair_markdown_text(
            md, text, issue_codes=["prose_fidelity"], source_pdf_path=source,
            allow_source_pdf_inference=False,
        )

    for absent in (None, tmp_path / "absent.pdf"):
        assert repair(old, absent)["repaired_text"] == old
    result = repair(old, pdf)
    assert result["ok"], result["regression_reasons"]
    assert result["applied"] == ["repair_prose_fidelity"]
    assert result["repaired_text"] == prefix + EXPECTED + "\n\n" + after
    assert not repair(result["repaired_text"], pdf)["changed"]
    assert md.read_text(encoding="utf-8") == old
