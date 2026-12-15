from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier

from kb.converter.config import ConvertConfig
from kb.converter.page_asset_cleanup import cleanup_unreferenced_assets
from kb.converter.page_cache import PageConversionCache
from kb.converter.page_figure_metadata import (
    reconcile_figure_metadata_from_markdown,
    rebuild_document_figure_identity,
)
from kb.converter.pipeline import PDFConverter


def _prepare(converter: PDFConverter, root: Path, page: int, number: int) -> str:
    name = f"page_{page}_fig_1.png"
    caption = f"Figure {number}. Caption on page {page}."
    (root / name).write_bytes(f"image {page}".encode())
    metadata = converter._persist_page_figure_metadata(
        assets_dir=root, page_index=page-1,
        figure_entries=[{"asset_name": name, "caption": caption, "fig_no": number, "fig_ident": str(number)}],
    )
    assert metadata[name]["caption"] == caption
    return f"![Figure {number}](./assets/{name})\n\n{caption}"


def _config(tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"test")
    return ConvertConfig(
        pdf_path=pdf, out_dir=tmp_path, translate_zh=False, llm=None, speed_mode="no_llm",
        start_page=0, end_page=-1, skip_existing=False, keep_debug=False,
    )


def test_workers_only_publish_their_own_page_until_all_captions_are_ready(tmp_path):
    converter = PDFConverter(_config(tmp_path))
    start = Barrier(3)

    def worker(page):
        start.wait(timeout=10)
        return _prepare(converter, tmp_path, page, 7 if page != 2 else 4)

    with ThreadPoolExecutor(max_workers=3) as pool:
        first, _, _ = pool.map(worker, (1, 3, 2))
    assert not (tmp_path / "figure_index.json").exists()
    assert not list(tmp_path.glob("fig_*.png"))
    for page in (1, 2, 3):
        index = tmp_path / f"page_{page}_fig_index.json"
        [item] = json.loads(index.read_text(encoding="utf-8"))["figures"]
        assert item["caption"].endswith(f"on page {page}.")
        assert "asset_name_alias" not in item

    rows = rebuild_document_figure_identity(tmp_path)
    assert [r["figure_id"] for r in rows] == ["fig_007_p001_i01", "fig_004", "fig_007_p003_i01"]
    assert (tmp_path / "fig_4.png").read_bytes() == b"image 2"
    assert not (tmp_path / "fig_7.png").exists()

    # Unchanged caption, but a previously ambiguous number is now unique.
    cleanup_unreferenced_assets(first, assets_dir=tmp_path)
    reconcile_figure_metadata_from_markdown(md=first, assets_dir=tmp_path)
    [only] = json.loads((tmp_path / "figure_index.json").read_text(encoding="utf-8"))["figures"]
    assert only["figure_id"] == "fig_007"
    assert (tmp_path / "fig_7.png").read_bytes() == b"image 1"
    assert not (tmp_path / "fig_4.png").exists()


def test_resumed_page_participates_in_duplicate_resolution_with_uncached_page(tmp_path):
    cfg = _config(tmp_path)
    converter = PDFConverter(cfg)
    cache = PageConversionCache(save_dir=tmp_path, pdf_path=cfg.pdf_path, cfg=cfg, total_pages=2)
    first = _prepare(converter, tmp_path, 1, 7)
    assert cache.store_page(0, first, assets_dir=tmp_path)
    cache.finish()
    rebuilt = tmp_path / "restored"
    rebuilt.mkdir()
    second = PageConversionCache(save_dir=tmp_path, pdf_path=cfg.pdf_path, cfg=cfg, total_pages=2)
    assert second.load_page(0, assets_dir=rebuilt) == first
    _prepare(converter, rebuilt, 2, 7)
    assert [r["page"] for r in rebuild_document_figure_identity(rebuilt)] == [1, 2]
    assert not (rebuilt / "fig_7.png").exists()
    converter._persist_page_figure_metadata(assets_dir=rebuilt, page_index=1, figure_entries=[])
    assert [r["page"] for r in rebuild_document_figure_identity(rebuilt)] == [1]
    assert (rebuilt / "fig_7.png").read_bytes() == b"image 1"
