from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.routers import library as library_router
from kb.converter import figure_assets
from kb.converter.figure_assets import refresh_figure_assets_from_pdf, scan_figure_asset_quality
from kb.converter.quality_repair import (
    append_conversion_repair_attempt,
    write_conversion_quality_result,
)

Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")


def _clean_markdown_text() -> str:
    return "\n".join(
        [
            "<!-- kb_page: 1 -->",
            "# Demo Paper",
            "",
            "## Abstract",
            "A complete abstract explains the purpose, method, and result of this demonstration paper.",
            "",
            "## Method",
            "The method paragraph contains stable searchable evidence for the converted document.",
            "",
            "## References",
            "[1] Ada Lovelace. Example reference. Journal of Testing, 2024.",
        ]
    )


def test_write_conversion_quality_result_resolves_stale_blocked_and_autofix_attempts(tmp_path: Path):
    md_path = tmp_path / "paper.en.md"
    md_path.write_text(_clean_markdown_text(), encoding="utf-8")

    write_conversion_quality_result(md_path, allow_source_pdf_inference=False)
    for stale_status in ("blocked", "autofix"):
        append_conversion_repair_attempt(
            md_path,
            event="post_convert_quality_gate",
            status=stale_status,
            action="reconvert",
            scope="document",
            issue_codes=["missing_references"],
            source="test",
            reason="Historical issue before reconversion.",
        )
        refreshed = write_conversion_quality_result(md_path, allow_source_pdf_inference=False)
        assert refreshed["recommended_action"] == "none"
        assert refreshed["auto_repair"]["remaining_issue_codes"] == []
        assert refreshed["latest_repair_attempt"]["status"] == "ready"
        assert refreshed["latest_repair_attempt"]["event"] == "quality_gate_verified"
        assert any(row.get("status") == stale_status for row in refreshed["repair_attempts"])


def test_active_research_qa_eval_root_isolates_unpatched_pytest_runs(monkeypatch, tmp_path: Path):
    default_root = library_router._DEFAULT_RESEARCH_QA_EVAL_ROOT
    monkeypatch.setattr(library_router, "_RESEARCH_QA_EVAL_ROOT", default_root)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/unit/test_conversion_quality_resolution.py::test")

    isolated = library_router._quality_repair_runs_path()
    assert isolated.parent != default_root

    custom_root = tmp_path / "custom_eval"
    monkeypatch.setattr(library_router, "_RESEARCH_QA_EVAL_ROOT", custom_root)
    assert library_router._quality_repair_runs_path() == custom_root / "repair_runs.jsonl"


def test_scan_figure_asset_quality_clamps_off_page_negative_bbox_coordinates(tmp_path: Path):
    assets = tmp_path / "assets"
    assets.mkdir()
    md_path = tmp_path / "paper.en.md"
    md_path.write_text("![Figure 4](./assets/page_9_fig_1.png)\n", encoding="utf-8")

    img = Image.new("RGB", (2720, 1971), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, 2600, 1850], outline="black", width=4)
    img.save(assets / "page_9_fig_1.png")

    (assets / "figure_index.json").write_text(
        json.dumps(
            {
                "figures": [
                    {
                        "page": 9,
                        "index": 1,
                        "asset_name": "page_9_fig_1.png",
                        "fig_no": 4,
                        "bbox": [-479.10, -182.84, 1093.43, 440.35],
                        "crop_bbox": [0.0, 0.0, 612.0, 443.35],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = scan_figure_asset_quality(md_path, target_dpi=320)
    assert report["status"] == "good"
    assert report["issue_count"] == 0


@pytest.mark.skipif(figure_assets.fitz is None, reason="PyMuPDF not available")
def test_refresh_figure_assets_from_pdf_upgrades_low_dpi_crop_to_target_dpi(tmp_path: Path):
    fitz = figure_assets.fitz
    pdf_path = tmp_path / "source.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(fitz.Rect(100, 120, 300, 260), color=(0, 0, 0), width=2)
    doc.save(str(pdf_path))
    doc.close()

    assets = tmp_path / "assets"
    assets.mkdir()
    md_path = tmp_path / "source.en.md"
    md_path.write_text("![Figure 1](./assets/page_1_fig_1.png)\n", encoding="utf-8")

    # Render an older 150 DPI crop first.
    doc = fitz.open(str(pdf_path))
    pix = doc[0].get_pixmap(clip=fitz.Rect(90, 100, 310, 270), dpi=150)
    pix.save(str(assets / "page_1_fig_1.png"))
    doc.close()

    (assets / "figure_index.json").write_text(
        json.dumps(
            {
                "figures": [
                    {
                        "page": 1,
                        "index": 1,
                        "asset_name": "page_1_fig_1.png",
                        "fig_no": 1,
                        "bbox": [100.0, 120.0, 300.0, 260.0],
                        "crop_bbox": [90.0, 100.0, 310.0, 270.0],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    res = refresh_figure_assets_from_pdf(md_path, pdf_path, target_dpi=320)
    assert res["ok"] is True
    assert res["refreshed"] == 1
    assert res["before"]["issue_counts"].get("low_resolution") == 1
    assert res["after"]["status"] == "good"
    assert res["after"]["issue_count"] == 0
