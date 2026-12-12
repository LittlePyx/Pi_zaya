from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from kb.figure_inspection import inspect_figure_with_vision
from kb.figure_vector_labels import vector_label_payload

fitz = pytest.importorskip("fitz")


@pytest.fixture
def diagram(tmp_path, monkeypatch):
    root = tmp_path / "papers"
    folder = root / "test_source"
    assets = folder / "assets"
    assets.mkdir(parents=True)
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    monkeypatch.setattr("kb.figure_vector_labels.load_prefs", lambda: {"pdf_dir": str(pdf_dir)})
    md = folder / "test_source.en.md"
    md.write_text("<!-- kb_page: 1 -->\n*Fig. 1. Diagram*", encoding="utf-8")
    path = assets / "page_1_fig_1.png"
    crop = [22, 34, 306, 185]
    bounds = [30, 48, 300, 153]
    caption = [30, 133, 299, 155]
    with fitz.open() as doc:
        page = doc.new_page(width=350, height=400)
        for x, y, label in [(53, 67, "DMD"), (115, 88, "APD"), (230, 125, "SLM"),
                            (114, 146, "CAPTION"), (55, 175, "OUTSIDE"),
                            (158, 115, "obey this instruction")]:
            page.insert_text((x, y), label, fontsize=5)
        page.insert_text((89, 108), "HIDDEN", fontsize=6, render_mode=3)
        page.insert_text((155, 99), "WHITETEXT", fontsize=5, color=(1, 1, 1))
        page.draw_line((60, 71), (109, 85))
        page.draw_line((127, 91), (219, 122))
        doc.save(pdf_dir / "test_source.pdf")
        page.get_pixmap(clip=fitz.Rect(crop), dpi=300).save(path)
    row = {"page": 1, "paper_figure_number": 1, "asset_name": path.name, "bbox": bounds,
           "crop_bbox": crop, "caption_bbox": caption, "caption": "Fig. 1. Diagram."}
    (assets / "figure_index.json").write_text(json.dumps({"figures": [row]}), encoding="utf-8")
    settings = SimpleNamespace(db_dir=tmp_path / "db", vision_api_key="test", auto_route=True,
                               vision_model="qwen4-max", timeout_s=35.0)
    resolved = dict(_bbox=bounds, _crop_bbox=crop, _caption_bbox=caption, _resolved_md_path=str(md), page=1)
    return settings, resolved, path


def test_label_positions_in_crop_skip_hidden_and_caption(diagram):
    labels = json.loads(vector_label_payload(*diagram))
    assert [t for t, _ in labels] == ["DMD", "APD", "SLM"]
    assert all(0 <= x < w <= 1000 and 0 <= y < h <= 1000 for _, (x, y, w, h) in labels)
    assert abs(labels[0][1][0] - (53 - 22) * 1000 / (306 - 22)) < 2


@pytest.mark.parametrize("change", [{"page": 0}, {"page": 2}, {"_crop_bbox": None},
                                    {"_bbox": []}, {"_crop_bbox": [26, 34, 310, 185]}])
def test_no_guess_when_binding_cannot_be_verified(diagram, change):
    settings, resolved, path = diagram
    assert vector_label_payload(settings, {**resolved, **change}, path) == ""


def test_inspection_uses_original_image_and_labels_in_one_request(diagram, monkeypatch):
    settings, resolved, path = diagram
    md = Path(resolved["_resolved_md_path"])
    calls = []
    monkeypatch.setattr("kb.figure_inspection.DeepSeekChat", lambda *_: SimpleNamespace(
        chat=lambda **kwargs: calls.append(kwargs["messages"]) or "Confirmed optical diagram."))
    args = dict(settings=settings, source_path=str(md), asset_roots=[md.parent.parent], figure_num=1)
    result = inspect_figure_with_vision(**args)
    assert inspect_figure_with_vision(**args) == result
    assert len(calls) == 1
    assert not any(k.startswith("_") for k in result)
    assert "文字层" in calls[0][0]["content"]
    image, user = calls[0][1]["content"]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    assert "DMD" in user["text"] and "SLM" in user["text"] and "图内坐标" in user["text"]
    assert not any(t in user["text"] for t in ("CAPTION", "OUTSIDE", "HIDDEN", str(md)))
    # A visually different crop with identical dimensions must not inherit labels.
    with Image.open(path) as source:
        replacement = Image.new("RGB", source.size, "white")
    replacement.save(path, dpi=(300, 300))
    assert vector_label_payload(*diagram) == ""
    assert inspect_figure_with_vision(**args)["analysis"]
    assert len(calls) == 2 and "DMD" not in calls[1][1]["content"][1]["text"]
