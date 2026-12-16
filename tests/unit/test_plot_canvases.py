"""A vector drawing can have an explicit crop even without any detected curves."""
from __future__ import annotations

import pytest

fitz = pytest.importorskip("fitz")

from kb.converter.figure_assets import scan_figure_asset_quality
from kb.converter.page_figure_metadata import extract_page_figure_caption_candidates, match_figure_entries_with_captions
from kb.converter.plot_panels import panel_captions, verified_plot_panels


def _plot(page, box, *, paper=True, numbers=True):
    with fitz.open() as drawing:
        canvas = drawing.new_page(width=box.width, height=box.height)
        if paper:
            canvas.draw_rect(canvas.rect, color=None, fill=(1, 1, 1))
        canvas.draw_line((20, box.height - 29), (box.width - 20, 41))
        for i in range(8):
            canvas.insert_text((15, 16 + i * 12), str(i) if numbers else "a", fontsize=8)
        page.show_pdf_page(box, drawing, 0)


def _caption(page, x, y, number=5):
    page.insert_text((x, y), f"Figure {number}. Rainfall by week, averaged over the sampling period.", fontsize=8)


def test_preserves_physical_asset_order_recovers_an_omitted_plot_and_ignores_remote_body_text():
    with fitz.open() as doc:
        page = doc.new_page(width=330, height=580)
        for i in range(2):
            _plot(page, fitz.Rect(45, 38 + i * 200, 274, 168 + i * 200))
            _caption(page, 45, 189 + i * 200, 6 + i)
        _caption(page, 45, 515, 6)
        caps = extract_page_figure_caption_candidates(page)
        assert len(caps) == 3
        rows = verified_plot_panels(page, [fitz.Rect(67, 278, 224, 319)], caps)
        assert len(rows) == 2 and rows[0].frame.y0 > rows[1].frame.y1
        used = panel_captions(rows, caps)
        assert [c["fig_no"] for c in used] == [6, 7]
        entries = [dict(bbox=list(p.frame), crop_bbox=list(p.clip)) for p in rows]
        result = match_figure_entries_with_captions(page=page, figure_entries=entries, caption_candidates=used)
        assert [r["fig_no"] for r in result] == [7, 6]
        assert all(fitz.Rect(r["crop_bbox"]).y1 < r["caption_bbox"][1] for r in result)


@pytest.mark.parametrize("defect", ["background", "labels", "prose", "crossing", "ambiguous", "caption", "mixed"])
def test_incomplete_or_ambiguous_physical_evidence_keeps_the_previous_detections(defect):
    with fitz.open() as doc:
        page = doc.new_page(width=330, height=530)
        _plot(page, fitz.Rect(45, 38, 274, 168), paper=defect != "background", numbers=defect != "labels")
        _caption(page, 45, 250 if defect == "caption" else 189)
        if defect == "crossing":
            page.insert_text((245, 78), "Cross-column text", fontsize=8)
        if defect == "prose":
            page.insert_text((51, 56), "Table 1. A printed table must not be replaced.", fontsize=8)
        caps = extract_page_figure_caption_candidates(page)
        if defect == "ambiguous":
            caps.append(dict(caps[0]))
        original = [fitz.Rect(90, 246, 198, 304)] if defect == "mixed" else []
        assert not verified_plot_panels(page, original, caps)


def test_missing_figures_are_reported_per_page_only_when_the_pdf_and_retained_caption_agree(tmp_path):
    source = tmp_path / "paper.pdf"
    with fitz.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=330, height=440)
            _plot(page, fitz.Rect(45, 38, 274, 168))
            _caption(page, 45, 189)
        doc.save(source)
    md = tmp_path / "paper.md"
    md.write_text("".join(f"<!-- kb_page: {n} -->\n\n**Figure 5.** Rainfall by week.\n\n" for n in (1, 2)),
                  encoding="utf-8")
    result = scan_figure_asset_quality(md, source_pdf_path=source)
    assert result["figures"] == 0 and result["refresh_recommended"]
    assert [r["page"] for r in result["issues"] if r["code"] == "incomplete_figure_layout"] == [1, 2]
    md.write_text(md.read_text(encoding="utf-8").replace("Figure 5", "Figure 6"), encoding="utf-8")
    assert not scan_figure_asset_quality(md, source_pdf_path=source)["issues"]


def test_two_fragments_of_one_drawing_require_identical_legacy_crops_before_combining():
    with fitz.open() as doc:
        page = doc.new_page(width=330, height=440)
        _plot(page, fitz.Rect(45, 38, 274, 168))
        _caption(page, 45, 189)
        caps = extract_page_figure_caption_candidates(page)
        detections = [fitz.Rect(80, 70, 142, 145), fitz.Rect(163, 70, 240, 145)]
        assert not verified_plot_panels(page, detections, caps)
        assert not verified_plot_panels(page, detections, caps, ordinary=lambda r: r)
        one, = verified_plot_panels(page, detections, caps, ordinary=lambda r: fitz.Rect(48, 50, 272, 175))
        assert all(one.clip.contains(r) for r in detections) and one.caption["fig_no"] == 5
        assert one.clip.y0 < 40


def test_vision_direct_checks_strokes_but_skips_caption_analysis_on_plain_text(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from kb.converter import page_vision_direct_page as vision

    calls = []

    def captions(page):
        calls.append(page.number)
        return extract_page_figure_caption_candidates(page)

    converter = SimpleNamespace(
        _extract_page_figure_caption_candidates=captions,
        _split_visual_rects_by_internal_captions=lambda **kw: kw["visual_rects"],
        _match_figure_entries_with_captions=match_figure_entries_with_captions,
        _persist_page_figure_metadata=lambda **kw: {r["asset_name"]: r for r in kw["figure_entries"]},
    )
    monkeypatch.setattr(vision, "_collect_visual_rects", lambda page: [])
    with fitz.open() as doc:
        page = doc.new_page(width=330, height=580)
        page.insert_text((45, 48), "This page contains text only.")
        options = dict(page_index=0, assets_dir=tmp_path, dpi=144)
        assert vision._extract_page_visual_assets(converter, page=page, **options) == ([], {}, [])
        assert calls == []

        page = doc.new_page(width=330, height=580)
        _plot(page, fitz.Rect(45, 98, 274, 228))
        _caption(page, 45, 249)
        names, metadata, rects = vision._extract_page_visual_assets(
            converter, page=page, page_index=1, assets_dir=tmp_path, dpi=144,
        )
        assert calls == [1]
        assert len(names) == len(rects) == 1 and (tmp_path / names[0]).is_file()
        assert metadata[names[0]]["fig_no"] == 5
