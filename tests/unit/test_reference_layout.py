from __future__ import annotations

import pytest

from kb.converter.reference_citation_diagnostics import plausible_reference_citation_indices
from kb.converter.reference_layout import restore_reference_layout, source_proves_missing_entries
from kb.reference_index import build_reference_catalog_from_md

fitz = pytest.importorskip("fitz")

BODY = "<!-- kb_page: 1 -->\n\n## S UPPLEMENTARY material\n\nOur observation [1] is preserved.\n\n"
TAIL = "## Appendix A\n\n[3] This is a numbered step and not a publication.\n\n![Figure 4](a.png)\n"
MARKER = "<!-- kb_page: 2 -->"
ENTRIES = [
    ("A. Adams (2018). First collection of blue samples.", "Journal of Testing, 8, 12-15."),
    ("B. Brown (2019). Second study of seasonal effects.", "Proceedings of the Testing Society, 9, 5-7."),
    ("C. Cook (2020). A field guide to orbital parameters.", "Journal of Testing, 10, 143-156."),
    ("D. Davis (2021). Observed trends in the active group.", "Review of Field Work, 15, 9-10."),
    ("E. Evans (2022). Two additional sample sets.", "Conference on Trial Evidence, 11, 120-131."),
]


def _paper(doc, *, numbered=False, gap=False, indent=True):
    def draw(page, y, line, x=70):
        page.insert_text((x, y), line, fontsize=10)

    page = doc.new_page()
    draw(page, 78, "References")
    y = 99
    chunks = [["## R EFERENCES"], []]
    for i, (author, venue) in enumerate(ENTRIES, 1):
        label = (f"[{i + int(gap and i >= 3)}] " if numbered else "")
        draw(page, y, label + author)
        chunks[int(i > 3)].append(label + author)
        if i == 3:
            page = doc.new_page()
            y = 70
        draw(page, y + 15, venue, 83 if indent else 70)
        chunks[int(i >= 3)].append(venue)
        y += 30
    draw(page, y + 18, "Appendix A")
    draw(page, y + 33, "[3] This is a numbered step and not a publication.")
    return (BODY + chunks[0][0] + "\n\n" + " ".join(chunks[0][1:]) + "\n\n" + MARKER + "\n\n"
            + " ".join(chunks[1]) + "\n\n" + TAIL)


@pytest.mark.parametrize("numbered", [True, False])
def test_restore_keeps_the_two_pages_of_one_entry_and_does_not_swallow_appendix(numbered):
    with fitz.open() as doc:
        before = _paper(doc, numbered=numbered)
        result, changes = restore_reference_layout(before, doc)
        assert len(changes) == 1 and changes[0]["entry_count"] == 5
        assert result.startswith(BODY + "## References\n\n")
        assert result.endswith(TAIL) and result.count(MARKER) == 1
        assert MARKER + "\n\n  Journal of Testing, 10" in result
        assert restore_reference_layout(result, doc) == (result, [])
    cat = build_reference_catalog_from_md(result)
    assert cat["ref_count"] == 5
    middle = cat["refs"][2]
    assert (middle["page_start"], middle["page_end"]) == (1, 2)
    assert middle["reference_text"].endswith("143-156.")
    assert "numbered step" not in str(cat)
    if not numbered:
        assert middle["synthetic_reference_number"] and middle["year"] == "2020"
        assert middle["title"] == "A field guide to orbital parameters"
        assert "Cook" in middle["authors"]


def test_diagnose_collapsed_author_year_only_if_the_source_is_available(tmp_path):
    path = tmp_path / "paper.pdf"
    with fitz.open() as doc:
        before = _paper(doc)
        doc.save(path)
        restored, _ = restore_reference_layout(before, doc)
    assert not source_proves_missing_entries(before, None, 2)
    assert source_proves_missing_entries(before, path, 2)
    assert not source_proves_missing_entries(restored, path, 5)


@pytest.mark.parametrize("insert", [
    "Personal annotation.", "我的批注", "<!-- reviewed -->", "![Figure 5](assets/s.png)", "| Data | value |",
])
def test_short_unrelated_content_in_a_long_bibliography_aborts_rewrite(insert):
    with fitz.open() as doc:
        before = _paper(doc).replace(MARKER, insert + "\n\n" + MARKER)
        assert restore_reference_layout(before, doc) == (before, [])


def test_mismatched_edition_partial_document_and_missing_number_are_not_repaired():
    with fitz.open() as doc:
        before = _paper(doc)
        for edition in (
            before.replace("2018", "1998"), before.replace(MARKER, ""), before.replace(MARKER, MARKER + "\n" + MARKER),
            before.replace("## R EFERENCES", "~~~md\n## R EFERENCES"),
        ):
            assert restore_reference_layout(edition, doc) == (edition, [])
    for options in ({"numbered": True, "gap": True}, {"indent": False}):
        with fitz.open() as doc:
            before = _paper(doc, **options)
            assert restore_reference_layout(before, doc) == (before, [])


def test_coordinate_values_and_real_citations_on_one_line():
    text = "We measured [300, 400, 600, 1000] hPa following [9, 11, 12] with the method of [5]."
    assert plausible_reference_citation_indices(text) == {5, 9, 11, 12}


def test_bibliographic_display_artifacts_need_matching_text_on_the_same_page():
    from kb.converter.reference_layout import reference_display_reflow

    source = "<!-- kb_page: 1 -->\n\n## References\n\n"
    url = "example.org / science / abstract / 54321."
    event = "Machine Learning (ICML), June 16 - 20, 2022. 2"
    printed = source + "https://example.org/science/abstract/54321.\n\n" + event + "\n\n" + MARKER
    before = source + f"$$\n{url}\n$$\n\n$$\n{event}\n$$\n\n" + MARKER
    assert reference_display_reflow(before, printed)
    assert not reference_display_reflow(before, printed.replace("54321", "54322"))
    assert not reference_display_reflow(before, source + MARKER + printed[len(source):-len(MARKER)])
    assert not reference_display_reflow(before + "\n$$\na=b\n$$", printed + "\na=b")
    with fitz.open() as doc:
        before = _paper(doc, numbered=True).replace(MARKER, "$$\na=b\n$$\n\n" + MARKER)
        assert restore_reference_layout(before, doc) == (before, [])


def test_compact_journal_and_preprint_do_not_invent_titles():
    from kb.reference_index import _fallback_title_from_raw_reference, parse_reference_line_metadata

    journal = "[1] A. Green et al. (Example Collaboration), Phys. Rev. D 99, 123456 (2021)."
    preprint = "[2] B. Adams, K. Lee, and J. Thomas, arXiv:1903.12345."
    for raw in (journal, preprint):
        assert not _fallback_title_from_raw_reference(raw)
        assert not parse_reference_line_metadata(raw).get("title")
    parsed = parse_reference_line_metadata(journal)
    assert parsed["venue"] == "Phys. Rev. D" and parsed["year"] == "2021"
    assert parsed["volume"] == "99" and parsed["pages"] == "123456"
    titled = '[3] A. Green, "The structure of the sample", Phys. Rev. D 99, 123456 (2021).'
    assert parse_reference_line_metadata(titled)["title"] == "The structure of the sample"


def test_different_date_placements_and_surnames_do_not_split_an_author_list():
    from kb.converter.reference_layout import _printed_accents
    from kb.reference_index import parse_reference_line_metadata
    from kb.reference_records import author_year_identity

    def identity(value):
        return author_year_identity(value, parse_reference_line_metadata)

    assert _printed_accents("Rubi˜no-Mart´ın, K¨ohler, Hloˇzek") == "Rubiño-Martín, Köhler, Hložek"
    assert _printed_accents("x ~ n \u0060a\u0060") == "x ~ n \u0060a\u0060"
    record = identity("Anna Bell, John Smith, and J. Small. What changed? Journal of Observations, 2017.")
    assert record["authors"].endswith("J. Small") and record["title"] == "What changed"
    record = identity("Consortium for Science Collaboration IV, First results. II. Uncertainty. 2019, J., 3, 54")
    assert record["authors"].endswith("Collaboration IV") and record["title"].startswith("First results. II.")
    record = identity("Smith, J., & Green, S. 2022, Sample Analysis (Cambridge)")
    assert record["title"] == "Sample Analysis" and record["year"] == "2022"
    record = identity("Adams, J., & Brown, K., How far can samples go? 2023, Journal, 25, 92")
    assert record["title"] == "How far can samples go"
    record = identity("Ronald E. New. Chapter 7: Model Selection. 2009. doi: 10.1000/ch7.")
    assert record["year"] == "2009" and record["title"].startswith("Chapter 7")


def test_audit_records_first_pass_misses_even_when_physical_continuation_is_confirmed():
    from tools.research_qa.audit_reference_catalogs import _inspect_edges

    pages = ["abcdefghijklmnopqrstuvwxyz012345", "xy12345678"]
    folded = pages[0] + pages[1]
    assert _inspect_edges(folded, pages, [pages[0], "  xy12345678"], 1, 2) == "short_continuation"
    assert _inspect_edges(folded, pages, [pages[0], "xy12345678"], 1, 2) == "unresolved"
    assert _inspect_edges(folded, pages, [pages[0], "  xy12345678"], 1, 1) == "unresolved"


def test_unrecognized_continuation_cannot_erase_a_page_of_dated_entries():
    from kb.converter.post_references import _format_references

    middle = ("and the new spectrometer model. 2015, Review, 811, 140. "
              "R. Peters and A. Jones, Sky data. 2015, Survey Notes, 1.")
    tail = "<!-- kb_page: 3 -->"
    source = "\n".join([
        "## References",
        "Adam Burke, Jane Cooper, and Alice Tan. 2019. Thermal cameras. Journal of Testing, 3, 5-8.",
        "Ann King, Daniel Smith, and Mary Wong. 2020. Observations at redshift z.",
        MARKER, middle, tail,
        "Ariel Johnson, Jim Brown, and Fox Chen. 2021. Sky data collected using two probes.",
    ])
    restored = _format_references(source)
    assert restored.split(MARKER)[1].split(tail)[0].strip() == middle
    assert restored.count("2015") == 2
    assert _format_references(restored) == restored


@pytest.mark.parametrize("reliable", [True, False])
def test_intervening_blank_is_recovered_only_from_dated_entries_inside_the_same_pdf_list(reliable):
    with fitz.open() as doc:
        lines = [BODY, "## References\n\n"]
        for page_no in range(1, 4):
            page = doc.new_page()
            if page_no == 1:
                page.insert_text((70, 50), "References")
            else:
                lines.append(f"<!-- kb_page: {page_no} -->\n\n")
            for i in range(2):
                n = (page_no - 1) * 2 + i + 1
                entry = f"[{n}] A. Author. Study {n} of the thermal boundary. Journal, {2010+n}."
                if not reliable and page_no == 2 and i == 1:
                    entry = f"[{n}] An unrelated observation on the next page of the document."
                page.insert_text((70, 90 + 24 * i), entry, fontsize=10)
                if page_no != 2:
                    lines.append(entry + "\n\n")
        source = "".join(lines)
        updated, report = restore_reference_layout(source, doc)
        if not reliable:
            assert (updated, report) == (source, [])
            return
        assert report[0]["entry_count"] == 6
        middle = updated.split(MARKER)[1].split("<!-- kb_page: 3 -->")[0]
        assert "[3] A. Author." in middle and "[4] A. Author." in middle and "[5]" not in middle
        assert restore_reference_layout(updated, doc) == (updated, [])


def test_matching_a_printed_title_cannot_change_its_inline_quantities_or_hide_equations():
    from kb.converter.reference_layout import reference_display_reflow

    heading = BODY + "## References\n\n"
    citation = "A. James. Detection of a signal at z = 2.34 from a survey."
    printed = heading + citation + " Journal of Physics, 2020.\n\n" + MARKER
    md = heading + "$$\n" + citation + "\n$$\n\n" + MARKER
    assert reference_display_reflow(md, printed)
    assert not reference_display_reflow(md, printed.replace("2.34", "2.35"))
    assert not reference_display_reflow(md, printed.replace("2.34", "-2.34"))
    assert not reference_display_reflow(md, printed.replace("2020", "undated"))
    assert not reference_display_reflow(md, heading + MARKER + printed[len(heading):-len(MARKER)])
    assert not reference_display_reflow(md + "\n$$\na = b\n$$", printed + "\na = b")


_RUNNING = "Analysis of signals from a satellite PREPRINT"


def _with_running_title(doc, *, repeated=True):
    first = doc.new_page()
    if repeated:
        first.insert_text((70, 44), _RUNNING, fontsize=9)
    first.insert_text((70, 86), "References", fontsize=10)
    for i, (author, venue) in enumerate(ENTRIES):
        first.insert_text((70, 102 + i * 28), author, fontsize=10)
        first.insert_text((84, 114 + i * 28), venue, fontsize=10)
    second = doc.new_page()
    second.insert_text((70, 44), _RUNNING, fontsize=9)
    second.insert_text((70, 90), "Appendix A", fontsize=11)
    second.insert_text((70, 107), "Table 4. Operating conditions.", fontsize=10)
    merged = " ".join(f"{author} {venue}" for author, venue in ENTRIES)
    return (BODY + "## References\n\n" + merged + "\n\n" + MARKER + "\n\n"
            + _RUNNING.replace("PREPRINT", "P REPRINT") + "\n\n" + TAIL)


def test_verified_running_title_before_appendix_is_not_another_bibliography_page():
    with fitz.open() as doc:
        before = _with_running_title(doc)
        after, sections = restore_reference_layout(before, doc)
        assert sections == [{"start_page": 1, "end_page": 1, "entry_count": 5, "style": "author_year"}]
        assert after.endswith(MARKER + "\n\n" + TAIL) and after.count("kb_page:") == 2
        assert build_reference_catalog_from_md(after)["ref_count"] == 5
        assert restore_reference_layout(after, doc) == (after, [])


@pytest.mark.parametrize("case", ["single", "annotation", "body", "extra", "number"])
def test_never_remove_unverified_material_at_the_next_page_boundary(case):
    with fitz.open() as doc:
        before = _with_running_title(doc, repeated=case != "single")
        if case == "annotation":
            before = before.replace("P REPRINT", "P REPRINT\n\nPersonal note.")
        elif case == "body":
            before = before.replace("## Appendix A", "## Additional results")
        elif case == "extra":
            before = before.replace("P REPRINT", "P REPRINT <!-- keep -->")
        elif case == "number":
            before = before.replace("P REPRINT", "P REPRINT 2023")
        assert restore_reference_layout(before, doc) == (before, [])


def _late_heading(doc, *, boundary=False):
    chunks = []
    for p in range(1, 4):
        page = doc.new_page()
        chunks.append(f"<!-- kb_page: {p} -->")
        if p == 1:
            page.insert_text((65, 74), "All observations are archived.")
            chunks.append("All observations are archived.")
        for j in range(3):
            n = (p - 1) * 3 + j + 1
            if n == (7 if boundary else 8):
                chunks.append("## References")
            entry = f"[{n}] A. Editor. Pilot measurements in season {n}. Test Letters (200{n})."
            chunks.append(entry)
            page.insert_text((65, 100 + j * 15), entry, fontsize=10)
    page.insert_text((65, 165), "Appendix A", fontsize=10)
    chunks.append(TAIL)
    return "\n\n".join(chunks)


@pytest.mark.parametrize("boundary", [False, True])
def test_heading_in_third_page_of_pdf_list_returns_to_first_printed_entry(boundary):
    with fitz.open() as doc:
        before = _late_heading(doc, boundary=boundary)
        actual, changes = restore_reference_layout(before, doc)
        assert changes == [dict(start_page=1, end_page=3, entry_count=9, style="numbered")]
        assert "All observations are archived.\n\n## References\n\n[1]" in actual
        assert actual.endswith(TAIL) and actual.count("## References") == 1
        assert restore_reference_layout(actual, doc) == (actual, [])
        refs = build_reference_catalog_from_md(actual)["refs"]
        assert [r["page_start"] for r in refs] == [1] * 3 + [2] * 3 + [3] * 3


@pytest.mark.parametrize("change", [
    ("[8]", "[1]"), ("[7]", "[6]"), ("[9]", "[10]"),
    ("[4]", "## Supplementary material\n\n[4]"),
    ("[4]", "An unrelated private annotation is here.\n\n[4]"),
    ("[4]", "![Figure 2](./assets/extra.png)\n\n[4]"),
    ("[4]", "<!-- keep this note -->\n\n[4]"),
    ("2004", "1978"),
])
def test_late_heading_never_crosses_number_restarts_or_unverified_content(change):
    with fitz.open() as doc:
        before = _late_heading(doc).replace(*change)
        assert restore_reference_layout(before, doc) == (before, [])
