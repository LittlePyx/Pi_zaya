"""Controls for whole-PDF evidence checks, independent of the public input files."""

from __future__ import annotations

import pytest

from tools.research_qa import converted_evidence_audit as audit


@pytest.mark.parametrize("sequence", [(1,), (1, 2, 2), (2, 1), (1, 3), (1, 1)])
def test_converted_pages_require_the_complete_ordered_sequence(sequence):
    with pytest.raises(ValueError, match="marker"):
        audit.split_pages("\n\n".join(f"<!-- kb_page: {p} -->" for p in sequence), 2)


def test_converted_audit_cannot_credit_a_page_match_as_a_single_chunk_match(tmp_path, monkeypatch):
    text = "# Test\n\n<!-- kb_page: 1 -->\n\nDelay was 15 ms.\n\n<!-- kb_page: 2 -->\n\nVoltage was 3 V."
    pages = audit.split_pages(text, 2)
    assert len(pages) == 2 and "Delay" in pages[0] and "Voltage" in pages[1]
    cases = [{"id": "delay", "groups": [
        {"paper": "trial", "page": 1, "terms": ["Delay", "15 ms"]},
        {"paper": "trial", "page": 1, "terms": ["Voltage"]},
        {"paper": "other", "page": 1, "terms": ["Delay"]},
        {"paper": "trial", "page": 2, "terms": ["3 V"]},
    ]}]
    meta = {"source_path": "trial.md", "page_start": 1}
    separated = [{"meta": meta, "text": s} for s in ("Delay was", "15 ms", "Voltage was 3 V.")]
    split = audit.assess_source("trial", pages, separated, cases)
    assert split["on_page"] == ["delay.1", "delay.4"]
    assert split["in_chunk"] == ["delay.2"]  # Expose a misassigned page instead of rewriting it.

    def convert(pdf, out, expected):
        assert pdf.name == "trial.pdf" and expected == 2
        (out / "assets").mkdir(parents=True)
        (out / "assets" / "chart.svg").write_text("<svg/>")
        return text, pages

    monkeypatch.setattr(audit, "convert_pdf", convert)
    path = tmp_path / "md" / "trial" / "trial.md"
    chunks, report = audit.prepare_converted_document(
        tmp_path / "trial.pdf", path, tmp_path / "out", 2, cases,
    )
    assert path.read_text(encoding="utf-8") == text
    assert (path.parent / "assets" / "chart.svg").read_text() == "<svg/>"
    assert all(h["id"] == h["meta"]["chunk_id"] == f"trial:{i}" for i, h in enumerate(chunks))
    assert report["in_chunk"] == report["on_page"] == ["delay.1", "delay.4"]


@pytest.mark.parametrize("relative", ["trial.md", "trial/trial.md", "wrong/trial.md", "trial/trial.txt"])
def test_reader_accepts_only_the_two_verified_document_layouts(tmp_path, monkeypatch, relative):
    import json
    from types import SimpleNamespace

    from tools.research_qa import audit_pdf_glyphs, local_reader_audit

    payload = {"cards": 2, "pages": [{"rank": n, "page": 2, "match": "passage", "boxes": [[0, 0, 1, 1]]} for n in (1, 2)]}
    monkeypatch.setattr(local_reader_audit.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(stdout=json.dumps(payload)))
    monkeypatch.setattr(audit_pdf_glyphs, "check_centers", lambda pdf, *a: {"checked": pdf.name})
    source = tmp_path / "markdown" / relative
    hits = [{"text": "Trial measurement", "meta": {"page_start": 2, "source_path": str(source)}}] * 2

    def read():
        return local_reader_audit.check_reader("conv", hits, work=tmp_path, script=tmp_path, port=1, table=True)

    if relative in {"trial.md", "trial/trial.md"}:
        assert all(row["checked"] == "trial.pdf" for row in read()["pages"])
    else:
        with pytest.raises(ValueError, match="source or page"):
            read()


def test_ruled_table_audit_never_credits_prose_duplicate_grids_or_transposed_columns():
    from tools.research_qa.audit_ruled_table_cells import _verify

    marker = "<!-- kb_page: 2 -->\n\n"
    grid = "| Location | Delay |\n| --- | --- |\n| East | 12 ms |\n| West | 7 ms |\n"
    printed = [["Location", "Delay"], ["East", "12ms"], ["West", "7ms"]]
    result = _verify(marker + grid, printed, 2)
    assert result["cells"] == 6 and result["digits"] == 3
    for broken in (grid.replace("12 ms", "21 ms"), grid.replace("West | 7 ms", "7 ms | West"),
                   grid + "\n" + grid, "Location Delay East 12 ms West 7 ms"):
        with pytest.raises(ValueError, match="cell sequence"):
            _verify(marker + broken, printed, 2)
    with pytest.raises(ValueError, match="physical page"):
        _verify(marker + grid, printed, 3)


def test_ruled_table_audit_preserves_an_empty_label_and_checks_the_divider_width():
    from tools.research_qa.audit_ruled_table_cells import _verify

    grid = "<!-- kb_page: 2 -->\n| Mode | Detail |\n| --- | --- |\n| A | 8 ms |\n|  | at 4 V |\n"
    printed = [["Mode", "Detail"], ["A", "8ms"], ["", "at4V"]]
    assert _verify(grid, printed, 2)["cells"] == 5
    for broken in (grid.replace("|  | at 4 V |", "| at 4 V |  |"), grid.replace("| --- | --- |", "| --- |")):
        with pytest.raises(ValueError, match="cell sequence"):
            _verify(broken, printed, 2)


@pytest.mark.parametrize(("actual", "wrong"), [
    ("3.25", "32.5"), ("3.25", "325"), ("−4.2", "4.2"), ("4%", "4"), ("±0.2", "+0.2"),
    ("≥5", "<5"), ("5 × 10−4", "5 × 104"), ("1/2", "12"),
])
def test_ruled_table_audit_catches_numeric_changes_even_when_the_digits_match(actual, wrong):
    from tools.research_qa.audit_ruled_table_cells import _signature, _verify

    grid = "<!-- kb_page: 1 -->\n| Label | Value |\n| --- | --- |\n| Trial | {} |\n"
    printed = [["Label", "Value"], ["Trial", _signature(actual)]]
    assert _verify(grid.format(actual), printed, 1)["symbols"]
    with pytest.raises(ValueError, match="cell sequence"):
        _verify(grid.format(wrong), printed, 1)
    assert _signature("5 × 10−4") == _signature("5 × $10^{-4}$")


def _verified_rows():
    return [dict(rank=i, page=i + 3, boxes=2, match="passage", verified=True,
                 alphanumeric=i * 5, digits=i) for i in [1, 5, 2, 4]]


def test_verified_replay_reopens_the_saved_conversation_in_display_order():
    from tools.research_qa.local_reader_audit import replay_verified_cards

    cards, hits = _verified_rows(), [{}] * 5
    pages = [dict(c, regions=2) for c in cards]

    def read(conv, saved):
        assert conv == "same" and saved is hits
        return {"cards": len(cards), "pages": pages}

    result = replay_verified_cards(read, "same", hits, cards)
    assert [p["rank"] for p in result["pages"]] == [1, 5, 2, 4]
    pages.reverse()
    with pytest.raises(ValueError, match="position"):
        replay_verified_cards(read, "same", hits, cards)


@pytest.mark.parametrize("key", ["rank", "regions", "page", "digits", "alphanumeric", "count"])
def test_verified_replay_fails_if_the_browser_and_pdf_api_disagree(key):
    from tools.research_qa.local_reader_audit import replay_verified_cards

    cards = _verified_rows()
    pages = [dict(c, regions=2) for c in cards]
    if key == "count":
        pages.pop()
    else:
        pages[2][key] += 1
    with pytest.raises(ValueError, match="PDF audit"):
        replay_verified_cards(lambda *_: {"cards": 4, "pages": pages}, "saved", [], cards)


def test_verified_replay_counts_ineligible_cases_without_opening_or_dropping_them(tmp_path, monkeypatch):
    from tools.research_qa import audit_default_local_turns as audit, audit_pdf_glyphs, offline_turn_audit

    def pdf_cards(client, conv, hits, directory):
        cards = _verified_rows()
        if conv == "short":
            return cards[:3]
        if conv == "partial":
            cards[-1].update(verified=False, match="partial")
        if conv == "ambiguous":
            cards[1].update(verified=False)
        return cards

    def ask(client, router, key, body, allowed, limit):
        return key, {"answer": "local"}, [{}] * (3 if key == "short" else 4)

    def reader(conv, hits):
        assert conv == "complete"
        return {"cards": 4, "pages": [dict(c, regions=2) for c in _verified_rows()]}

    monkeypatch.setattr(audit, "_ask", ask)
    monkeypatch.setattr(audit, "_matched_groups", lambda *_: {"found": []})
    monkeypatch.setattr(offline_turn_audit, "visible_groups", lambda a, hits, *_: (len(hits), 0))
    monkeypatch.setattr(audit_pdf_glyphs, "check_cards", pdf_cards)
    ids = ["complete", "partial", "short", "ambiguous"]
    cases = [{"id": k, "groups": [{"paper": "paper"}], "query": k} for k in ids]
    report = audit._turns(None, None, cases, {"paper": "p.md"}, "library", 6, reader=reader, pdf_cards=tmp_path)
    assert list(report["questions"]) == ids
    assert report["totals"]["reader_skipped"] == 3
    assert report["totals"]["reader_cases"] == 1
    assert report["totals"]["reader_cards"] == 4
    assert report["totals"]["visible"] == 15
    assert report["totals"]["pdf_verified"] == 13
    assert all("reader_skipped" in report["questions"][k] for k in ids[1:])
    skipped = audit._turns(None, None, cases[1:], {"paper": "p.md"}, "library", 6, reader=reader, pdf_cards=tmp_path)
    assert skipped["totals"]["reader_cases"] == skipped["totals"]["reader_cards"] == 0

    def broken(*_):
        raise RuntimeError("browser error")

    with pytest.raises(RuntimeError, match="library/complete"):
        audit._turns(None, None, cases, {"paper": "p.md"}, "library", 6, reader=broken, pdf_cards=tmp_path)


def test_verified_replay_cli_requires_the_pdf_audit_before_reading_files(monkeypatch, capsys):
    import sys

    from tools.research_qa.audit_default_local_turns import main

    monkeypatch.setattr(sys, "argv", ["audit", "--collection", "heldout", "--pdf-dir", "absent", "--replay-verified"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--replay-verified requires --pdf-cards" in capsys.readouterr().err


def test_manual_navigation_can_report_a_partial_match_but_cannot_verify_it(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from tools.research_qa import audit_pdf_glyphs, local_reader_audit

    payload = {"cards": 0, "pages": [
        {"rank": n, "page": n, "match": "partial", "boxes": [[0, 0, 1, 1]]} for n in (1, 2)
    ]}
    monkeypatch.setattr(local_reader_audit.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(stdout=json.dumps(payload)))
    monkeypatch.setattr(audit_pdf_glyphs, "check_centers", lambda *a: {"alphanumeric": 5, "digits": 2})
    source = tmp_path / "markdown" / "sample.md"
    hits = [{"text": "The change was 14%.", "meta": {"page_start": n, "source_path": str(source)}} for n in (1, 2)]

    def read(other):
        return local_reader_audit.check_reader("conv", hits, work=tmp_path, script=tmp_path, port=1,
                                               table=not other, other=other)

    assert all(not e["verified"] and e["match"] == "partial" for e in read(True)["pages"])
    with pytest.raises(ValueError, match="complete passage"):
        read(False)
    payload["pages"][0]["boxes"] = []
    with pytest.raises(ValueError):
        read(True)


def test_reader_waits_for_the_delayed_scan_and_its_child_before_removing_the_profile(monkeypatch):
    from tools.research_qa import local_reader_audit as reader

    finished = []

    class Worker:
        def __init__(self, name):
            self.name = name

        def join(self, timeout):
            assert timeout > 0
            finished.append(self.name)
            workers.remove(self)
            if self.name == "kb_refs_conv_warm_delay":
                workers.append(Worker("kb_refs_conv_warm"))

    existing = Worker("kb_refs_conv_warm")
    workers = [existing, Worker("another-job"), Worker("kb_refs_conv_warm_delay")]
    monkeypatch.setattr(reader.threading, "enumerate", lambda: workers)
    with pytest.raises(RuntimeError, match="outlived"):
        reader._finish_reader_workers({existing}, timeout=0)
    reader._finish_reader_workers({existing})
    assert finished == ["kb_refs_conv_warm_delay", "kb_refs_conv_warm"]
    assert workers[0] is existing
