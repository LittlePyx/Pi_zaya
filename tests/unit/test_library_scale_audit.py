from __future__ import annotations

from tools.research_qa import audit_library_scale as scale


def test_distractors_are_unique_nonempty_and_do_not_use_annotations():
    def doc(title, body):
        return {"title": title, "full_text": [{"paragraphs": [body]}], "qas": object()}

    sources = {
        "2209.0107": doc("Last", "Last paragraph."),
        "2209.0103": doc("Prior", "Same   passage."),
        "2209.0102": doc("Source", "Same passage."),
        "2209.0104": doc("Source", "Different edition."),
        "2209.0105": doc("Empty", "  "),
        "2209.0106": doc("New", "Existing."),
        "2209.0101": doc("Earlier", "Earlier article."),
    }
    original = {"2209.0101"}
    keys = {scale._digest([{"text": "existing."}])}
    papers = list(scale._distractors(sources, original, keys))
    assert [key for key, _ in papers] == ["2209.0102", "2209.0107"]
    assert all("page_start" not in row["meta"] for _, rows in papers for row in rows)
    assert scale._peak_mb() > 0
