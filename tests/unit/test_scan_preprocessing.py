from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from kb.converter.page_vision_direct_page import process_vision_direct_page
from kb.converter.scan_preprocessing import prepare_scan_png, scan_render_dpi

fitz = pytest.importorskip("fitz")


@pytest.fixture(autouse=True)
def default_dpi(monkeypatch):
    monkeypatch.delenv("KB_PDF_VISION_DPI", raising=False)


def _scan(doc, *, colour=False, visible=False, hidden=False, text=True, scale=1):
    page = doc.new_page(width=324 * scale, height=432 * scale)
    img = Image.new("RGB", (540, 720), "#e1e1e1")
    draw = ImageDraw.Draw(img)
    if text:
        for y in range(44, 688, 21):
            draw.text((28, y), "Previously recorded paper  0123456789.  Results.", fill="#969696")
    if colour:
        draw.rectangle((20, 200, 110, 315), fill="#d52d31")
    buf = BytesIO()
    img.save(buf, format="PNG")
    page.insert_image(page.rect, stream=buf.getvalue())
    if visible or hidden:
        page.insert_textbox(page.rect, "A page with previously scanned body text. " * 6,
                            fontsize=8, render_mode=3 if hidden else 0)
    return page


def test_normal_and_quality_mode_enhance_only_text_scans():
    with fitz.open() as doc:
        page = _scan(doc)
        assert scan_render_dpi(page, "normal", 220) == 280
        assert scan_render_dpi(page, "full_llm", 220) == 300
        assert scan_render_dpi(page, "ultra_fast", 150) is None
        assert scan_render_dpi(page, "no_llm", 220) is None
        assert scan_render_dpi(page, "normal", 300) is None
        assert scan_render_dpi(_scan(doc, hidden=True), "normal", 220) == 280


@pytest.mark.parametrize("kwargs", [{"colour": True}, {"visible": True}, {"text": False}, {"scale": 3.5}])
def test_colour_blank_born_digital_and_oversized_pages_preserved(kwargs):
    with fitz.open() as doc:
        assert scan_render_dpi(_scan(doc, **kwargs), "normal", 220) is None
        assert scan_render_dpi(doc.new_page(), "normal", 220) is None


def test_respect_explicit_override_and_broken_payload(monkeypatch):
    monkeypatch.setenv("KB_PDF_VISION_DPI", "210")
    with fitz.open() as doc:
        assert scan_render_dpi(_scan(doc), "normal", 210) is None
    assert prepare_scan_png(b"damaged") == b"damaged"


def test_scan_processing_reaches_single_vision_call_without_changing_source(tmp_path, monkeypatch):
    sent = []
    converter = SimpleNamespace(
        _vision_formula_overlay_enabled=lambda: False,
        _convert_page_with_vision_guardrails=lambda **kwargs: sent.append(kwargs["png_bytes"]) or "Recognized",
        _postprocess_vision_page_markdown=lambda md, **kwargs: md,
    )
    monkeypatch.setattr("kb.converter.page_vision_direct_page._extract_page_visual_assets", lambda *a, **kw: ([], {}, []))
    with fitz.open() as doc:
        p = _scan(doc)
        before = p.get_pixmap(dpi=120).tobytes()
        md = process_vision_direct_page(converter, page=p, page_index=0, total_pages=1, pdf_path=tmp_path / "a.pdf",
                                        assets_dir=tmp_path, speed_mode="normal", speed_config={"compress": 0},
                                        dpi=220, mat=fitz.Matrix(220 / 72, 220 / 72))
        assert md == "Recognized" and len(sent) == 1
        with Image.open(BytesIO(sent[0])) as image:
            assert image.mode == "L" and image.size == (1260, 1680)
            low, high = image.getextrema()
            assert high - low > 115
        assert p.get_pixmap(dpi=120).tobytes() == before


def test_dark_scan_smooths_magnified_pixel_steps_instead_of_sharpening():
    image = Image.new("L", (120, 40), 255)
    ImageDraw.Draw(image).rectangle((20, 7, 35, 33), fill=0)
    buf = BytesIO()
    image.save(buf, format="PNG")
    with Image.open(BytesIO(prepare_scan_png(buf.getvalue()))) as processed:
        assert processed.size == image.size
        assert 0 < processed.getpixel((20, 18)) < processed.getpixel((19, 18)) < 255
        assert processed.getpixel((25, 18)) == 0
        assert processed.getpixel((100, 18)) == 255


def test_faded_text_receives_limited_contrast_recovery_while_blank_crops_are_preserved():
    for ink, paper in [(171, 208), (210, 218)]:
        image = Image.new("L", (120, 80), paper)
        ImageDraw.Draw(image).rectangle((20, 12, 35, 65), fill=ink)
        buf = BytesIO()
        image.save(buf, format="PNG")
        result = prepare_scan_png(buf.getvalue())
        if paper - ink < 15:
            assert result == buf.getvalue()
        else:
            with Image.open(BytesIO(result)) as restored:
                dark, light = restored.getextrema()
                assert 2 * (paper - ink) <= light - dark < 3 * (paper - ink)


def test_ocr_control_uses_token_multiplicity_and_pooled_counts():
    from tools.research_qa.audit_conversion_signals import _aggregate, _terms

    terms = _terms("The data, data density was 120.5%.")
    assert terms["data"] == 2 and terms["120.5"] == 1
    counts = _aggregate([
        {"reference": 40, "enhanced": True, "before_matches": 30, "before_total": 32,
         "after_matches": 38, "after_total": 42},
        {"reference": 10, "enhanced": False, "before_matches": 2, "before_total": 8,
         "after_matches": 2, "after_total": 8},
    ])
    assert counts["samples"] == 2 and counts["enhanced"] == 1
    assert counts["before"]["recall"] == 0.64 and counts["before"]["precision"] == 0.8
    assert counts["after"]["recall"] == counts["after"]["precision"] == 0.8
    empty = _aggregate([{
        "reference": 100, "enhanced": True, "before_matches": 0, "before_total": 0,
        "after_matches": 90, "after_total": 100,
    }])
    assert empty["before"]["empty"] == 1 and empty["before"]["precision"] is None
    assert empty["before"]["recall"] == 0 and empty["after"]["recall"] == 0.9
