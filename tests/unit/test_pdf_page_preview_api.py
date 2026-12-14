from __future__ import annotations

from pathlib import Path

import fitz

from kb.figure_inspection import render_source_pdf_page_png, resolve_source_pdf_page_info


def _write_two_page_pdf(pdf_path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page(width=400, height=520)
    p1.insert_text((48, 80), "Page 1: Single-Pixel Imaging Equation (1)")
    p2 = doc.new_page(width=400, height=520)
    p2.insert_text((48, 80), "Page 2: Quantitative Comparison Table 1")
    doc.save(pdf_path)
    doc.close()


def test_resolve_and_render_source_pdf_page_preview(tmp_path: Path) -> None:
    md_root = tmp_path / "md"
    pdf_root = tmp_path / "pdf"
    paper_dir = md_root / "TestPaper-2026"
    paper_dir.mkdir(parents=True)
    pdf_root.mkdir(parents=True)

    md_path = paper_dir / "TestPaper-2026.en.md"
    md_path.write_text("<!-- kb_page: 1 -->\n# TestPaper\n\n<!-- kb_page: 2 -->\n## Results\n", encoding="utf-8")
    pdf_path = pdf_root / "TestPaper-2026.pdf"
    _write_two_page_pdf(pdf_path)

    info = resolve_source_pdf_page_info(
        source_path=str(md_path),
        asset_roots=[md_root],
        pdf_root=pdf_root,
        page=2,
        highlight_text="Quantitative Comparison Table 1",
        include_markdown=True,
    )
    assert info["available"] is True
    assert info["page"] == 2
    assert info["page_count"] == 2
    assert info["pdf_name"] == "TestPaper-2026.pdf"
    assert "/api/figures/page-render?" in info["image_url"]
    assert info["highlight_matched"] is True
    assert info["highlight_match_kind"] == "passage"
    assert len(info["highlight_boxes"]) >= 1
    first_box = info["highlight_boxes"][0]
    assert 0.0 <= first_box["x"] <= 1.0
    assert 0.0 <= first_box["y"] <= 1.0
    assert 0.0 < first_box["w"] <= 1.0
    assert 0.0 < first_box["h"] <= 1.0
    assert "## Results" in info["markdown_page_text"]

    no_match = resolve_source_pdf_page_info(
        source_path=str(md_path),
        asset_roots=[md_root],
        pdf_root=pdf_root,
        page=2,
        highlight_text="nonexistent quantum hologram phrase",
    )
    assert no_match["highlight_matched"] is False
    assert no_match["highlight_match_kind"] == "none"
    assert no_match["highlight_boxes"] == []

    clamped = resolve_source_pdf_page_info(
        source_path=str(md_path),
        asset_roots=[md_root],
        pdf_root=pdf_root,
        page=99,
    )
    assert clamped["page"] == 2

    png_bytes = render_source_pdf_page_png(
        source_path=info["source_id"],
        asset_roots=[md_root],
        pdf_root=pdf_root,
        page=2,
        dpi=144,
    )
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 500


def test_source_pdf_page_preview_rejects_outside_roots(tmp_path: Path) -> None:
    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    allowed_root.mkdir()
    outside_root.mkdir()
    outside_md = outside_root / "Secret.en.md"
    outside_md.write_text("# Secret\n", encoding="utf-8")
    _write_two_page_pdf(outside_root / "Secret.pdf")

    info = resolve_source_pdf_page_info(
        source_path=str(outside_md),
        asset_roots=[allowed_root],
        pdf_root=outside_root,
        page=1,
    )
    assert info["available"] is False
    assert info["page_count"] == 0
