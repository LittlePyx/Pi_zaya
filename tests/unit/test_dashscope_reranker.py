from __future__ import annotations

from pathlib import Path

from kb.config import Settings
from kb.dashscope_reranker import (
    is_dashscope_rerank_enabled,
    maybe_rerank_hits_with_dashscope,
)


def _dashscope_settings() -> Settings:
    return Settings(
        text_api_key="sk-test",
        text_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        text_model="deepseek-v4.1-flash",
        vision_api_key="sk-test",
        vision_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        vision_model="qwen4-max",
        db_dir=Path("tmp_db"),
        chat_db_path=Path("tmp_chat.sqlite3"),
        library_db_path=Path("tmp_lib.sqlite3"),
        timeout_s=30.0,
        max_retries=0,
    )


def test_dashscope_reranker_is_opt_in_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KB_DASHSCOPE_RERANK_ENABLED", raising=False)
    s = _dashscope_settings()
    assert is_dashscope_rerank_enabled(s) is False
    assert is_dashscope_rerank_enabled(s, explicit_enabled=True) is True

    hits = [
        {"id": f"h{i}", "score": 20.0 - i, "text": f"passage {i}", "meta": {"heading_path": "Results"}}
        for i in range(6)
    ]
    out, trace = maybe_rerank_hits_with_dashscope("query", hits, settings_obj=s, explicit_enabled=False)
    assert trace == {"enabled": False, "applied": False}
    assert [h["id"] for h in out] == [h["id"] for h in hits]


def test_dashscope_reranker_preserves_protected_prefix_and_bm25_score_scale() -> None:
    s = _dashscope_settings()
    hits = [
        {"id": "h0", "score": 30.0, "text": "exact title hit 0", "meta": {"heading_path": "Abstract"}},
        {"id": "h1", "score": 26.0, "text": "exact metric hit 1", "meta": {"heading_path": "Table 1"}},
        {"id": "h2", "score": 18.0, "text": "weak lexical match", "meta": {"heading_path": "Intro"}},
        {"id": "h3", "score": 15.0, "text": "medium match", "meta": {"heading_path": "Method"}},
        {"id": "h4", "score": 12.5, "text": "strong semantic match for image-free sensing", "meta": {"heading_path": "Conclusions"}},
        {"id": "h5", "score": 9.0, "text": "tail hit outside window", "meta": {"heading_path": "Appendix"}},
    ]

    def _fake_scorer(pairs):
        # Rerankable window is [h2, h3, h4] (candidate_limit=5, protected_prefix=2)
        assert len(pairs) == 3
        assert pairs[2][1].startswith("[Conclusions] ")
        return [0.05, 0.42, 0.94]

    out, trace = maybe_rerank_hits_with_dashscope(
        "无图像目标分类单像素传感",
        hits,
        settings_obj=s,
        explicit_enabled=True,
        candidate_limit=5,
        protected_prefix=2,
        scorer_override=_fake_scorer,
    )
    assert trace["applied"] is True
    assert [h["id"] for h in out] == ["h0", "h1", "h4", "h3", "h2", "h5"]
    # Verbatim text restored without "[Heading] " prefix
    assert out[2]["text"] == "strong semantic match for image-free sensing"
    # Monotonic BM25 scale preserved above tail score (9.0)
    assert out[2]["score"] > out[3]["score"] > out[4]["score"] > out[5]["score"]
    assert out[2]["score"] >= 18.0


def test_dashscope_reranker_demotes_bibliography_reference_chunks() -> None:
    s = _dashscope_settings()
    hits = [
        {"id": "h0", "score": 25.0, "text": "protected top", "meta": {"heading_path": "Abstract"}},
        {"id": "h_ref", "score": 16.0, "text": "[42] Image-free single-pixel LiDAR.", "meta": {"heading_path": "Paper / References"}},
        {"id": "h_body", "score": 14.0, "text": "Fast image-free detection in LiDAR.", "meta": {"heading_path": "Paper / 6. 3D imaging"}},
    ]
    out, trace = maybe_rerank_hits_with_dashscope(
        "无图像激光雷达",
        hits,
        settings_obj=s,
        explicit_enabled=True,
        candidate_limit=3,
        protected_prefix=1,
        scorer_override=lambda _pairs: [0.90, 0.72],
    )
    assert trace["applied"] is True
    assert [h["id"] for h in out] == ["h0", "h_body", "h_ref"]


def test_dashscope_reranker_fails_open_to_bm25_on_timeout_or_error() -> None:
    s = _dashscope_settings()
    hits = [
        {"id": f"h{i}", "score": 25.0 - i, "text": f"passage {i}", "meta": {"heading_path": "Method"}}
        for i in range(6)
    ]

    def _broken_scorer(_pairs):
        raise TimeoutError("simulated DashScope network timeout")

    out, trace = maybe_rerank_hits_with_dashscope(
        "query",
        hits,
        settings_obj=s,
        explicit_enabled=True,
        scorer_override=_broken_scorer,
    )
    assert trace["enabled"] is True
    assert trace["applied"] is False
    assert trace["fallback"] == "fail_open_bm25"
    assert [h["id"] for h in out] == [h["id"] for h in hits]
    assert [h["score"] for h in out] == [h["score"] for h in hits]
