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

    payload = {"pages": [{"rank": n, "page": 2, "boxes": []} for n in (1, 2)]}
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
