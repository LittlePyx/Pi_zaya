from __future__ import annotations

import json
from pathlib import Path

from kb.config import Settings
from kb.converter.quality_repair import conversion_quality_result_path
from kb.llm import DeepSeekChat
from kb.library_dual_anchor import enrich_library_hits_with_complementary_passages
from kb.provided_premises import attach_supplied_source_passages
from kb.reasoning_router import normalize_reasoning_mode, resolve_answer_reasoning_settings


def _sample_settings(**overrides) -> Settings:
    base = dict(
        text_api_key="sk-test",
        text_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        text_model="deepseek-v4.1-flash",
        vision_api_key="sk-test",
        vision_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        vision_model="qwen4-max",
        db_dir=Path("tmp_db"),
        chat_db_path=Path("tmp_chat.sqlite3"),
        library_db_path=Path("tmp_library.sqlite3"),
        timeout_s=60.0,
        max_retries=1,
    )
    base.update(overrides)
    return Settings(**base)


def test_dual_anchor_bundles_complementary_limitations_block(tmp_path: Path) -> None:
    md_path = tmp_path / "OE-2020-Single-pixel.en.md"
    md_path.write_text(
        "\n".join(
            [
                "<!-- kb_page: 1 -->",
                "# Single-pixel imaging 12 years on: a review",
                "",
                "## Abstract",
                "",
                "Single-pixel imaging offers high sensitivity at infrared and terahertz wavelengths and "
                "supports precise depth and timing resolution with low-cost single-point detectors.",
                "",
                "<!-- kb_page: 16 -->",
                "## 9. Conclusions",
                "",
                "Despite these advantages, it remains indispensable to reduce both the data acquisition time "
                "and computational reconstruction time, which continue to limit real-time frame rate.",
            ]
        ),
        encoding="utf-8",
    )
    conversion_quality_result_path(md_path).write_text(
        json.dumps({"index_status": "ready", "evidence_unreliable_pages": []}),
        encoding="utf-8",
    )

    initial_hits = [
        {
            "score": 28.5,
            "text": (
                "Single-pixel imaging offers high sensitivity at infrared and terahertz wavelengths and "
                "supports precise depth and timing resolution with low-cost single-point detectors."
            ),
            "meta": {
                "source_path": str(md_path),
                "heading_path": "Single-pixel imaging 12 years on: a review / Abstract",
                "page_start": 1,
                "page_end": 1,
            },
        }
    ]

    enriched = enrich_library_hits_with_complementary_passages(
        initial_hits,
        prompt="这篇 2020 年综述如何总结单像素成像的优缺点？",
    )
    assert len(enriched) == 1
    meta = enriched[0]["meta"]
    assert meta.get("same_source_evidence_bundle") is True
    assert meta.get("source_passage_count") == 2
    passages = meta.get("source_passages") or []
    assert len(passages) == 2
    assert any("9. Conclusions" in str(p.get("heading_path") or "") for p in passages)

    plan = attach_supplied_source_passages(
        {
            "slots": [
                {
                    "index": 1,
                    "preferred_system": "system_a",
                    "source_path": str(md_path),
                    "evidence_quote": "Single-pixel imaging offers high sensitivity at infrared and terahertz wavelengths",
                }
            ]
        },
        enriched,
    )
    direct_rows = plan["slots"][0].get("direct_source_evidence") or []
    assert len(direct_rows) == 2
    assert {int(r.get("page_start") or 0) for r in direct_rows} == {1, 16}


def test_dual_anchor_respects_quarantined_pages(tmp_path: Path) -> None:
    md_path = tmp_path / "Quarantined.en.md"
    md_path.write_text(
        "\n".join(
            [
                "<!-- kb_page: 1 -->",
                "## Abstract",
                "",
                "Single-pixel imaging offers strong non-visible wavelength imaging sensitivity and low detector cost.",
                "",
                "<!-- kb_page: 9 -->",
                "## Conclusions",
                "",
                "However, limitations remain in acquisition time, frame rate, and computational cost for real-time imaging.",
            ]
        ),
        encoding="utf-8",
    )
    conversion_quality_result_path(md_path).write_text(
        json.dumps({"index_status": "ready_with_warnings", "evidence_unreliable_pages": [9]}),
        encoding="utf-8",
    )

    initial_hits = [
        {
            "score": 20.0,
            "text": "Single-pixel imaging offers strong non-visible wavelength imaging sensitivity and low detector cost.",
            "meta": {"source_path": str(md_path), "heading_path": "Abstract", "page_start": 1, "page_end": 1},
        }
    ]
    enriched = enrich_library_hits_with_complementary_passages(
        initial_hits,
        prompt="总结优缺点 pros and cons",
    )
    assert not enriched[0]["meta"].get("same_source_evidence_bundle")


def test_reasoning_router_fast_vs_deep_dashscope_and_timeouts() -> None:
    assert normalize_reasoning_mode(None) == "fast"
    assert normalize_reasoning_mode("FAST") == "fast"
    assert normalize_reasoning_mode("deep") == "deep"
    assert normalize_reasoning_mode("thinking") == "deep"

    fast_ds = _sample_settings(text_model="deepseek-v4.1-flash")
    assert resolve_answer_reasoning_settings(fast_ds, "fast") is fast_ds

    deep_ds = resolve_answer_reasoning_settings(fast_ds, "deep")
    assert deep_ds.text_model == "qwen4-max"
    assert deep_ds.deepseek_thinking_mode == "enabled"
    assert deep_ds.timeout_s >= 110.0
    # Auxiliary settings remain fast untouched
    assert fast_ds.text_model == "deepseek-v4.1-flash"
    assert fast_ds.deepseek_thinking_mode == ""

    explicit_pro = _sample_settings(text_model="deepseek-v4-pro")
    assert resolve_answer_reasoning_settings(explicit_pro, "deep").text_model == "deepseek-v4-pro"

    native_ds = _sample_settings(
        text_base_url="https://api.deepseek.com/v1",
        text_model="deepseek-v4.1-flash",
    )
    assert resolve_answer_reasoning_settings(native_ds, "deep").text_model == "deepseek-v4-pro"

    qwen_fast = _sample_settings(text_model="qwen3.7-plus-2026-05-26")
    qwen_deep = resolve_answer_reasoning_settings(qwen_fast, "deep")
    assert qwen_deep.text_model == "qwen4-max"
    assert qwen_deep.deepseek_thinking_mode == "enabled"

    fast_client = DeepSeekChat(fast_ds)
    deep_client = DeepSeekChat(deep_ds)
    assert deep_client._stream_total_timeout_s() > fast_client._stream_total_timeout_s()
