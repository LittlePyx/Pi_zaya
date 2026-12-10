from __future__ import annotations

from kb.converter.post_processing import postprocess_markdown
from kb.source_blocks import build_source_blocks, doc_id_for_path
from kb.table_index import build_table_index_payload, table_chunks_from_markdown


def test_postprocess_restores_headers_on_headless_cross_page_continued_tables_preserving_page_markers() -> None:
    raw_md = "\n".join(
        [
            "<!-- kb_page: 4 -->",
            "",
            "**Table 1.** Quantitative motion deblurring comparison.",
            "",
            "| Method | GoPro PSNR | HIDE PSNR | Params (M) |",
            "| --- | --- | --- | --- |",
            "| DeblurGAN-v2 | 29.55 | 26.61 | 60.9 |",
            "| MIMO-UNet+ | 32.45 | 29.99 | 16.1 |",
            "",
            "<!-- kb_page: 5 -->",
            "",
            "| MPRNet | 32.66 | 30.96 | 20.1 |",
            "| --- | --- | --- | --- |",
            "| Restormer | 32.92 | 31.22 | 26.1 |",
            "",
            "<!-- kb_page: 6 -->",
            "",
            "**Table 1 (continued)**",
            "",
            "| NAFNet | 33.69 | 31.32 | 67.9 |",
        ]
    )

    out = postprocess_markdown(raw_md)

    assert "<!-- kb_page: 4 -->" in out
    assert "<!-- kb_page: 5 -->" in out
    assert "<!-- kb_page: 6 -->" in out
    assert out.count("| Method | GoPro PSNR | HIDE PSNR | Params (M) |") == 3

    blocks = build_source_blocks(out, doc_id=doc_id_for_path("demo/deblur.md"))
    payload = build_table_index_payload("demo/deblur.md", blocks, version=1)

    assert payload["table_count"] == 1
    assert payload["row_count"] == 5
    stitched = payload["tables"][0]
    assert stitched["table_number"] == 1
    assert stitched["page_start"] == 4
    assert stitched["page_end"] == 6
    assert [row["row_label"] for row in stitched["rows"]] == [
        "DeblurGAN-v2",
        "MIMO-UNet+",
        "MPRNet",
        "Restormer",
        "NAFNet",
    ]


def test_table_index_rescues_existing_unrepaired_headless_continuation_and_keeps_distinct_tables_separate() -> None:
    legacy_md = "\n".join(
        [
            "<!-- kb_page: 2 -->",
            "",
            "**Table 1.** First benchmark.",
            "",
            "| Model | PSNR | SSIM |",
            "| --- | --- | --- |",
            "| Baseline | 28.10 | 0.842 |",
            "",
            "<!-- kb_page: 3 -->",
            "",
            "| Ours | 31.45 | 0.918 |",
            "| --- | --- | --- |",
            "| Ours-Large | 32.04 | 0.927 |",
            "",
            "<!-- kb_page: 4 -->",
            "",
            "**Table 2.** Ablation study.",
            "",
            "| Variant | PSNR | SSIM |",
            "| --- | --- | --- |",
            "| w/o Gate | 30.11 | 0.895 |",
        ]
    )

    chunks = table_chunks_from_markdown(legacy_md, source_path="demo/legacy.md", schema_version=2)
    row_chunks = [c for c in chunks if c["meta"]["structured_kind"] == "table_row"]

    t1_rows = [c for c in row_chunks if c["meta"]["table_number"] == 1]
    t2_rows = [c for c in row_chunks if c["meta"]["table_number"] == 2]

    assert [c["meta"]["table_row_label"] for c in t1_rows] == ["Baseline", "Ours", "Ours-Large"]
    assert all(c["meta"]["page_start"] == 2 and c["meta"]["page_end"] == 3 for c in t1_rows)
    assert [c["meta"]["table_row_label"] for c in t2_rows] == ["w/o Gate"]
