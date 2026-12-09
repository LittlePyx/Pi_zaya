from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

from kb.config import Settings
from kb.figure_inspection import (
    extract_explicit_figure_number,
    inspect_figure_with_vision,
    resolve_figure_for_citation,
)

def _create_paper_with_figure(tmp_path: Path) -> tuple[Path, Path]:
    paper_dir = tmp_path / "db" / "SciAdv-2017-Adaptive-SPI"
    assets_dir = paper_dir / "assets"
    assets_dir.mkdir(parents=True)
    md_path = paper_dir / "SciAdv-2017-Adaptive-SPI.en.md"
    md_path.write_text("<!-- kb_page: 2 -->\n## Results\n\n*Fig. 1. Optical setup schematic.*\n", encoding="utf-8")
    img_path = assets_dir / "page_2_fig_1.png"
    Image.new("RGB", (12, 12), color=(240, 244, 248)).save(img_path, format="PNG")
    (assets_dir / "figure_index.json").write_text(
        json.dumps(
            {
                "version": 1,
                "figures": [
                    {
                        "page": 2,
                        "asset_name": "page_2_fig_1.png",
                        "paper_figure_number": 1,
                        "caption": "Fig. 1. Schematic of the adaptive foveated single-pixel camera setup.",
                        "figure_block_id": "blk_fig_001",
                        "caption_block_id": "blk_cap_001",
                        "anchor_id": "fg_00001",
                        "caption_anchor_id": "p_00004",
                        "figure_scope": "main",
                        "binding_confidence": 0.96,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return tmp_path / "db", md_path


def test_resolve_figure_for_citation_matches_block_anchor_and_heading(tmp_path: Path) -> None:
    db_root, md_path = _create_paper_with_figure(tmp_path)

    assert extract_explicit_figure_number("Walk through Fig. 12 panels") == 12
    assert extract_explicit_figure_number("图 3 的光路结构") == 3

    by_block = resolve_figure_for_citation(
        source_path=str(md_path),
        asset_roots=[db_root],
        block_id="blk_cap_001",
        vision_available=True,
    )
    assert by_block["matched"] is True
    assert by_block["figure_num"] == 1
    assert by_block["figure_label"] == "Fig. 1"
    assert "/api/references/asset?path=" in by_block["asset_url"]

    by_heading = resolve_figure_for_citation(
        source_path="SciAdv-2017-Adaptive-SPI.pdf",
        asset_roots=[db_root],
        heading_path="Adaptive foveated single-pixel imaging / Results / Figure 1",
    )
    assert by_heading["matched"] is True
    assert by_heading["figure_num"] == 1

    non_figure = resolve_figure_for_citation(
        source_path=str(md_path),
        asset_roots=[db_root],
        block_id="blk_methods_999",
        heading_path="Adaptive foveated single-pixel imaging / Discussion",
        evidence_quote="The frame rate reached 20 Hz in dynamic scenes.",
    )
    assert non_figure == {"matched": False}


def test_inspect_figure_with_vision_routes_to_vision_model_and_caches(tmp_path: Path, monkeypatch) -> None:
    db_root, md_path = _create_paper_with_figure(tmp_path)
    calls: list[dict] = []

    def _fake_chat(self, messages, **kwargs):
        calls.append({"messages": messages, "kwargs": kwargs})
        return "1. **原图视觉结构**：包含 DMD 与单像素探测器光路。\n2. **图注原文核对**：与图注一致。"

    monkeypatch.setattr("kb.figure_inspection.DeepSeekChat.chat", _fake_chat)

    settings = Settings(
        text_api_key="sk-test",
        text_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        text_model="deepseek-v4.1-flash",
        vision_api_key="sk-test",
        vision_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        vision_model="qwen4-max",
        db_dir=db_root,
        chat_db_path=tmp_path / "chat.sqlite3",
        library_db_path=tmp_path / "lib.sqlite3",
        timeout_s=45.0,
        max_retries=0,
        auto_route=True,
    )
    res1 = inspect_figure_with_vision(
        settings=settings,
        source_path=str(md_path),
        asset_roots=[db_root],
        block_id="blk_cap_001",
        question="光路包含哪些器件？",
        locale="zh",
    )
    assert res1["matched"] is True
    assert res1["model"] == "qwen4-max"
    assert "DMD" in res1["analysis"]
    assert len(calls) == 1
    user_parts = calls[0]["messages"][1]["content"]
    assert user_parts[0]["type"] == "image_url"
    assert user_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")

    # Second identical call hits in-memory cache
    res2 = inspect_figure_with_vision(
        settings=settings,
        source_path=str(md_path),
        asset_roots=[db_root],
        block_id="blk_cap_001",
        question="光路包含哪些器件？",
        locale="zh",
    )
    assert res2["analysis"] == res1["analysis"]
    assert len(calls) == 1
