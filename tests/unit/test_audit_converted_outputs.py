from __future__ import annotations

from hashlib import sha256
import json

import pytest

from tools.research_qa import audit_converted_outputs as audit


_SOURCE = {"paper": {"pages": 2, "sha256": "fixed-pdf"}}
_PAGE = "<!-- kb_page: 1 -->\n\n| row | 3 |\n\n![Figure](./assets/page_1_fig_1.png)\n\n<!-- kb_page: 2 -->\n\nBody."


def _make(root, *, text=_PAGE, picture=b"image", raw=b"original", cache_hit=False):
    directory = root / "paper"
    cache = directory / ".conversion_cache"
    (directory / "assets").mkdir(parents=True)
    (directory / "output.md").write_text(text, encoding="utf-8")
    if picture:
        (directory / "assets/page_1_fig_1.png").write_bytes(b"\x89PNG\r\n\x1a\n" + picture)
    meta = dict(page_output_fingerprint="version", config_fingerprint="config", status="ready")
    manifest = dict(**meta, source_fingerprint="fixed-pdf", total_pages=2, stored=[1, 2], hits=[1] if cache_hit else [])
    for n in (1, 2):
        target = cache / "pages" / f"{n:05d}"
        target.mkdir(parents=True)
        value = raw if n == 1 else b"second"
        (target / "page.txt").write_bytes(value)
        item = dict(**meta, page_number=n, markdown_sha256=sha256(value).hexdigest())
        (target / "entry.json").write_text(json.dumps(item), encoding="utf8")
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    return root


def test_every_page_and_referenced_asset_count_even_if_markdown_is_identical(tmp_path):
    a = _make(tmp_path / "a")
    b = _make(tmp_path / "b")
    stat = audit.compare(a, b, _SOURCE)
    assert stat["totals"]["pages"] == 2 and stat["totals"]["stable_papers"] == 1
    assert "Body." not in json.dumps(stat)
    c = _make(tmp_path / "c", picture=b"changed pixels", raw=b"changed run")
    changed = audit.compare(a, c, _SOURCE)["papers"]["paper"]["changed"]
    assert changed == {
        "md": [], "raw": [1], "tables": [], "figures": [1], "table_images": [],
        "equation_images": [], "display_math": [], "raw_display_math": [],
    }
    d = _make(tmp_path / "d", text=_PAGE.replace("| 3 |", "| 4 |"))
    diff = audit.compare(a, d, _SOURCE)
    assert diff["totals"]["stable_papers"] == 0 and diff["papers"]["paper"]["changed"]["tables"] == [1]


@pytest.mark.parametrize("kwargs", [
    {"cache_hit": True}, {"picture": b""}, {"text": _PAGE.replace("page: 2", "page: 1")},
    {"text": _PAGE.replace("page_1_fig", "page_2_fig")}, {"text": _PAGE.replace("./assets/", "../assets/")},
])
def test_same_defect_on_both_sides_is_not_a_successful_repeat(tmp_path, kwargs):
    with pytest.raises((ValueError, FileNotFoundError)):
        audit.compare(_make(tmp_path / "a", **kwargs), _make(tmp_path / "b", **kwargs), _SOURCE)


def test_independent_work_and_matching_edition_are_required(tmp_path):
    a, b = _make(tmp_path / "a"), _make(tmp_path / "b")
    with pytest.raises(ValueError, match="different directories"):
        audit.compare(a, a, _SOURCE)
    with pytest.raises(ValueError, match="pinned edition"):
        audit.compare(a, b, {"paper": {"sha256": "other", "pages": 2}})
    (b / "paper/.conversion_cache/pages/00001/page.txt").write_text("overwritten", encoding="utf8")
    with pytest.raises(ValueError, match="stale"):
        audit.compare(a, b, _SOURCE)


def test_source_formula_images_are_a_separate_physical_page_check(tmp_path):
    md = _PAGE + "\n![Equation (7) from the original PDF](./assets/page_2_eq_3.png)"
    a = _make(tmp_path / "a", text=md)
    b = _make(tmp_path / "b", text=md)
    for path, content in ((a, b"one"), (b, b"two")):
        (path / "paper/assets/page_2_eq_3.png").write_bytes(b"\x89PNG\r\n\x1a\n" + content)
    diff = audit.compare(a, b, _SOURCE)
    changed = diff["papers"]["paper"]["changed"]
    assert changed["equation_images"] == [2] and not changed["figures"]
    assert not diff["papers"]["paper"]["same"]
    with pytest.raises(ValueError, match="displaced"):
        audit._assets(a / "paper", 1, md)


def test_formula_changes_are_separate_from_prose_and_page_snapshots(tmp_path):
    formula = "$$\nN_{e}ff\n$$\n\n$$x=2$$"
    a = _make(tmp_path / "a", text=_PAGE + "\n" + formula, raw=formula.encode())
    b = _make(tmp_path / "b", text=_PAGE.replace("Body.", "Text.") + "\n" + formula,
              raw=formula.replace("_{e}", "e").encode())
    c = _make(tmp_path / "c", text=_PAGE + "\n$$x=2$$\n\n$$\nN_{e}ff\n$$", raw=formula.encode())
    result = audit.compare(a, b, _SOURCE)
    assert "N_{e}" not in json.dumps(result)
    changed = result["papers"]["paper"]["changed"]
    assert changed["display_math"] == [] and changed["raw_display_math"] == [1]
    changed = audit.compare(a, c, _SOURCE)["papers"]["paper"]["changed"]
    assert changed["display_math"] == [2] and changed["raw_display_math"] == []


def test_math_audit_ignores_escapes_and_fences_and_rejects_incomplete_blocks(tmp_path):
    text = "\\$$ and normal prose\n~~~py\n$$\n~~~\n$$x=2$$"
    assert audit._display_math(text, 1) == [sha256(b"x=2").hexdigest()]
    with pytest.raises(ValueError, match="Unpaired display math delimiter on page 2"):
        audit.snapshot(_make(tmp_path / "a", text=_PAGE + "\n$$\nmissing") / "paper", _SOURCE["paper"])


def test_alignment_reports_missing_positions_without_changing_markers(tmp_path, monkeypatch):
    from kb.converter import quality_repair
    from tools.research_qa import audit_multi_evidence

    converted = _make(tmp_path / "converted")
    calls = []

    def offsets(text, path, snap_to_line_start):
        assert text == _PAGE and path == tmp_path / "paper.pdf" and not snap_to_line_start
        return {1: 0}

    monkeypatch.setattr(audit_multi_evidence, "_pages", lambda path, spec: calls.append((path, spec)))
    monkeypatch.setattr(quality_repair, "_page_marker_offsets_from_pdf_text", offsets)
    report = audit.alignment(tmp_path, converted, _SOURCE)["paper"]
    assert calls == [(tmp_path / "paper.pdf", _SOURCE["paper"])]
    assert report["offsets"] == {1: 0} and report["missing"] == [2]
    assert report["cpu_ms"] >= 0 and report["md_sha256"] == sha256(_PAGE.encode()).hexdigest()
    assert "Body." not in json.dumps(report)
    assert (converted / "paper/output.md").read_text(encoding="utf8") == _PAGE

    monkeypatch.setattr(quality_repair, "_page_marker_offsets_from_pdf_text", lambda *a, **k: {1: 0, 3: 8})
    with pytest.raises(ValueError, match="Invalid page"):
        audit.alignment(tmp_path, converted, _SOURCE)


def test_reuse_consumes_the_pinned_conversion_and_only_writes_to_the_new_library(tmp_path, monkeypatch):
    from tools.research_qa import converted_evidence_audit as reader

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"pinned edition")
    spec = {"sha256": sha256(pdf.read_bytes()).hexdigest(), "pages": 2}
    output = _make(tmp_path / "input") / "paper"
    manifest = output / ".conversion_cache" / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["source_fingerprint"] = spec["sha256"]
    manifest.write_text(json.dumps(meta))
    path = tmp_path / "isolated" / "paper" / "paper.md"
    monkeypatch.setattr(reader, "convert_pdf", lambda *a: pytest.fail("A replay should not reconvert the PDF"))
    before = {f: f.read_bytes() for f in output.rglob("*") if f.is_file()}
    chunks, report = reader.prepare_converted_document(pdf, path, output, 2, [], reuse=spec)
    assert before == {f: f.read_bytes() for f in output.rglob("*") if f.is_file()}
    assert chunks and report["pages"] == 2 and report["converter"] == "version" and report["config"] == "config"
    assert report["sha256"] == sha256(_PAGE.encode()).hexdigest() and path.read_text(encoding="utf8") == _PAGE
    assert (path.parent / "assets/page_1_fig_1.png").read_bytes() == before[output / "assets/page_1_fig_1.png"]
    second = tmp_path / "other" / "paper.md"
    for mismatch in [{"sha256": "other"}, {"pages": 5}]:
        with pytest.raises(ValueError, match="PDF edition"):
            reader.prepare_converted_document(pdf, second, output, 2, [], reuse={**spec, **mismatch})
    meta["hits"] = [2]
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="fresh conversion"):
        reader.prepare_converted_document(pdf, second, output, 2, [], reuse=spec)
    assert not second.parent.exists()


def test_replay_refuses_to_mix_live_and_reused_conversions(monkeypatch, capsys):
    import sys
    from tools.research_qa.audit_default_local_turns import main

    monkeypatch.setattr(sys, "argv", ["audit", "--collection", "heldout", "--pdf-dir", "absent",
                                      "--full-conversion", "--converted-dir", "absent"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "--converted-dir" in capsys.readouterr().err


def test_heading_changes_are_counted_without_disclosing_content_or_moving_sections():
    from tools.research_qa.heading_audit import _verify_changes

    output = "<!-- kb_page: 1 -->\n## 1. Method\n4 hours\n<!-- kb_page: 2 -->\n## 2 Checks\n"
    source = output.replace("4 hours", "### 4 hours")
    outline = [(1, "Method", 1), (1, "2 Checks", 2), (2, "Unavailable", 2)]
    summary = _verify_changes(source, output, {2: "chart"}, outline, 2)
    assert summary["before"] == 3 and summary["after"] == 2
    assert summary["matched"] == 2 and summary["bookmarks"] == 3
    assert all(s not in json.dumps(summary) for s in ("hours", "Method", "Unavailable"))
    with pytest.raises(ValueError, match="lost its heading"):
        _verify_changes(source, output, {2: "chart"}, [(1, "4 hours", 1)], 2)
    with pytest.raises(ValueError, match="changed source text"):
        _verify_changes(source, output.replace("4 hours", "5 hours"), {2: "chart"}, outline, 2)
    with pytest.raises(ValueError, match="repair locations"):
        _verify_changes(source, output.replace("## 2 Checks", "2 Checks"), {2: "chart"}, outline, 2)


def test_heading_repair_reports_delimiters_separately_and_rejects_unrelated_edits():
    from tools.research_qa.heading_audit import _repair_comparison

    headings = "<!-- kb_page: 1 -->\n## 1. Private method\n4 hours\n$x = \x00a\x01$\n"
    expected = headings.replace("\x00", "(").replace("\x01", ")")
    check = _repair_comparison(headings, expected, expected)
    assert not check["repair_matches"] and check["repair_with_delimiters_matches"]
    assert check["repair_sha256"] == check["with_delimiters_sha256"]
    assert "Private" not in json.dumps(check)
    unchanged = _repair_comparison(headings, headings, headings)
    assert unchanged["repair_matches"] and unchanged["repair_with_delimiters_matches"]
    for extra in (expected.replace("4 hours", "5 hours"), expected.replace("1 -->", "2 -->")):
        changed = _repair_comparison(headings, expected, extra)
        assert not changed["repair_matches"] and not changed["repair_with_delimiters_matches"]
        assert changed["repair_sha256"] != changed["with_delimiters_sha256"]


def test_paint_check_rejects_a_missing_glyph_and_points_from_another_row():
    from types import SimpleNamespace

    from tools.research_qa.audit_printed_notation import _projection, _selection

    page = SimpleNamespace(rect=SimpleNamespace(width=100, height=100))
    ink = [("a", 10, 20, 22, 8), ("b", 20, 20, 22, 8), ("c", 20, 40, 42, 8)]
    box = dict(x=.08, y=.18, w=.14, h=.04)
    _selection(page, ink, [0, 1], [box])
    for changed in (dict(box, w=.04), dict(box, h=.3)):
        with pytest.raises(ValueError, match="glyph"):
            _selection(page, ink, [0, 1], [changed])
    text = r"Temp $\chi_{f}$ = $4^{+2}_{-3}$."
    plain, offsets, levels = _projection(text)
    assert plain == "Tempχf=4+2-3."
    assert "".join(d or "." for d in levels) == "....._..^^__."
    assert text[offsets[7][0]:offsets[-2][1]] == "$4^{+2}_{-3}$"


def test_even_a_matching_file_name_does_not_validate_wrong_crop_pixels(tmp_path):
    import fitz

    from tools.research_qa.audit_printed_notation import _crop

    (tmp_path / "assets").mkdir()
    target = tmp_path / "assets/page_1_eq_1.png"
    link = "![Equation (5) from the original PDF](./assets/page_1_eq_1.png)"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((25, 36), "A = B (5)", fontsize=10)
        page.get_pixmap(dpi=240, clip=(21, 24, 84, 45), annots=False).save(target)
        assert _crop(page, link, tmp_path, "5", 70, 80, 210, 70)["width"] == 210
        page.get_pixmap(dpi=240, clip=(24, 24, 87, 45), annots=False).save(target)
        with pytest.raises(ValueError, match="Crop differs"):
            _crop(page, link, tmp_path, "5", 70, 80, 210, 70)
