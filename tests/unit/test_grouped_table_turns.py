from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from tools.research_qa import audit_grouped_table_turns as audit


def _page():
    labels = ["z50", "z100", *[f"a{i}" for i in range(34)], "msl", "u100", "q100"]
    headers = ["ID"] + [f"{group} / {metric}" for group in audit._GROUPS for metric in "ptn"]
    rows = [headers, ["---"] * 10, *[[s, *list("123456789")] for s in labels]]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def test_followup_questions_keep_absolute_row_positions_and_cannot_drop_unknown_rows():
    cases = audit._cases(_page(), "remaining")
    assert len(cases) == 34 and len(audit._cases(_page(), "initial")) == 5
    assert "10 days" in cases[0]["prompt"] and cases[0]["prompt"].startswith("What")
    assert "12 hours" in cases[1]["prompt"] and "显著性" in cases[1]["prompt"]
    assert [c["index"] for c in cases] == list(range(3, 37))
    for source in [_page().replace("a10 ", "a11 "), _page().replace("msl", "missing"),
                   _page().replace("2 days", "3 days")]:
        with pytest.raises(ValueError):
            audit._cases(source, "all")


def test_seeing_the_right_page_or_label_alone_never_counts_as_an_exact_result():
    case = audit._cases(_page(), "initial")[0]
    row = case["row"]
    caption = "Table 5. Detailed significance test results."
    document = {"source_path": "example.md", "page_start": 50, "page_end": 50}
    hit = {"text": row, "meta": {**document, "table_number": 5, "table_row_index": 1, "table_row_label": "z50",
                                  "table_caption": caption, "local_grouped_row": True, "local_grouped_column": "12 hours", "citation_plan_evidence_quote": row}}
    table = {"caption": caption, "headers": case["headers"], "values": case["values"], "check_columns": False,
             "anchor": "c1", "prose_anchor": "", "column_group": "12 hours"}
    card = {**document, "reader_evidence_quote": row, "anchor": "c1"}
    pdf = {"page": 50, "rank": 1, "verified": True, "match": "passage"}

    def check(h=hit, t=table, c=card, a=row, p=pdf):
        saved = {"content": a, "meta": {"paper_guide_contracts": {"render_packet": {"cite_details": [c]}},
                                         "local_evidence_tables": [t]}}
        return audit._check(case, "example.md", [h], row, saved, [p])

    assert check()["verified"]
    wrong = deepcopy(table)
    wrong["values"][3], wrong["values"][4] = wrong["values"][4], wrong["values"][3]
    assert not check(t=wrong)["verified"]
    assert not check(t={**table, "column_group": "10 days"})["verified"]
    assert not check(h={**hit, "text": "a different row"})["verified"]
    assert not check(t={**table, "headers": table["headers"][1:]})["verified"]
    assert not check(c={**card, "source_path": "other.md"})["verified"]
    assert not check(c={**card, "anchor": "other"})["verified"]
    assert not check(a=row.replace("1", "2"))["verified"]
    assert not check(p={**pdf, "match": "partial"})["verified"]
    assert not check(p={**pdf, "verified": False})["verified"]
    assert not audit._check(case, "", [], "", {}, [])["verified"]
    assert all(s not in json.dumps(check()) for s in ["example.md", case["prompt"], case["row"]])


def test_explicit_one_row_mode_does_not_relax_four_card_reader_checks(tmp_path, monkeypatch):
    from tools.research_qa import audit_pdf_glyphs, local_reader_audit

    payload = {"cards": 1, "pages": [
        {"rank": 1, "page": 1, "match": "passage", "boxes": [[0, 0, 1, 1]]}
    ]}
    monkeypatch.setattr(local_reader_audit.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(stdout=json.dumps(payload)))
    monkeypatch.setattr(audit_pdf_glyphs, "check_centers", lambda *a: {"alphanumeric": 5, "digits": 2})
    source = tmp_path / "markdown" / "sample.md"
    hits = [{"text": "The change was 14%.", "meta": {"page_start": 1, "source_path": str(source)}}]

    def read(**kw):
        return local_reader_audit.check_reader("conv", hits, work=tmp_path, script=tmp_path, port=1, **kw)

    assert read(grouped=True)["pages"][0]["verified"]
    for mode in [{}, {"table": True}, {"grouped": True, "other": True}, {"grouped": True, "table": True}]:
        with pytest.raises(ValueError):
            read(**mode)
    payload["pages"][0]["match"] = "partial"
    with pytest.raises(ValueError, match="complete passage"):
        read(grouped=True)


def test_parameter_journey_rejects_changed_header_sign_label_or_physical_row():
    lines = ["| Parameter |  |", "| --- | --- |"] + [f"| Name {i} | −{i} |" for i in range(1, 17)]
    case = audit._parameter_cases("\n".join(lines))[0]
    row = case["row"]
    source = {"source_path": "sample.md", "page_start": 4, "page_end": 4}
    meta = dict(**source, table_number=0, local_parameter_row="I", table_row_index=1,
                table_row_label="Name 1", table_caption="Table I. Parameters", citation_plan_evidence_quote=row)
    table = dict(caption=meta["table_caption"], headers=case["headers"], values=case["values"],
                 parameter_row=True, anchor="t", check_columns=True)
    card = dict(**source, reader_evidence_quote=row, anchor="t")
    pdf = dict(rank=1, verified=True, match="passage", page=4, index=1)

    def check(m=meta, t=table, p=pdf):
        saved = {"content": row, "meta": {"paper_guide_contracts": {"render_packet": {"cite_details": [card]}},
                                          "local_evidence_tables": [t]}}
        return audit._check(case, "sample.md", [{"meta": m, "text": row}], row, saved, [p])["verified"]

    assert check()
    assert not check(t=dict(table, headers=["Parameter", "Value"]))
    assert not check(t=dict(table, values=["Name 1", "1"]))
    assert not check(t=dict(table, parameter_row=False))
    assert not check(m=dict(meta, table_number=1))
    assert not check(m=dict(meta, local_parameter_row="II"))
    assert not check(p=dict(pdf, index=2))
    with pytest.raises(ValueError):
        audit._parameter_cases("\n".join(lines[:15]))


def test_parameter_ink_check_rejects_clipped_sign_spill_and_reversed_boxes(monkeypatch):
    from tools.research_qa import audit_estimate_table as grid

    monkeypatch.setattr(grid, "_physical", lambda trace: [["A", "−7"]])

    def glyph(letter, x, y):
        return (ord(letter), 1, (x, y), (x - 1, y - 1, x + 1, y + 1))

    trace = [{"font": "example", "chars": [
        glyph("A", 320, 483), glyph("−", 501, 483), glyph("7", 511, 483),
        glyph("0", 511, 498), glyph("x", 280, 483),
    ]}]
    left = [.31, .48, .06, .01]
    right = [.5, .48, .04, .01]

    def check(boxes, row="| A | −7 |"):
        return grid._selection(trace, 1000, 1000, row, boxes)

    assert check([left, right]) == {"index": 1, "digits": 1, "alphanumeric": 2, "glyphs": 3}
    with pytest.raises(ValueError):
        check([left, right], "| A | 7 |")
    for boxes in [[right, left], [right], [left, [.51, .48, .03, .01]], [left, [.5, .48, .04, .03]],
                  [[.26, .48, .1, .01], right], [[.31, .48, .2, .01], right]]:
        with pytest.raises(ValueError):
            check(boxes)
