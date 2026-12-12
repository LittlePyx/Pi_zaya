from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb.agent.types import AgentTrace
from kb.config import Settings
from kb.dashscope_reranker import maybe_rerank_hits_with_dashscope
from kb.llm import DeepSeekChat, _deepseek_completion_extra_body
from kb.reasoning_router import apply_answer_budget, resolve_answer_reasoning_settings
from kb.research_trace import finish_trace
from kb.turn_performance import active_phase, end_phase, measure_phase, measured_turn, phase_metrics, start_phase


def _settings() -> Settings:
    return Settings(text_api_key="fixture-secret", text_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    text_model="qwen4-max", vision_api_key=None, vision_base_url="", vision_model="",
                    db_dir=Path("."), chat_db_path=Path("unused"), library_db_path=Path("unused"),
                    max_retries=0, timeout_s=35)


def _deep(prompt: str, sources: list[str], max_tokens=4096, **kwargs):
    settings = resolve_answer_reasoning_settings(_settings(), "deep")
    return apply_answer_budget(settings, mode="deep", prompt=prompt, max_tokens=max_tokens,
                               hits=[{"meta": {"source_path": s}} for s in sources], **kwargs)


@pytest.fixture(autouse=True)
def _without_overrides(monkeypatch):
    for var in ("KB_DEEP_THINKING_BUDGET_MAX", "KB_DEEPSEEK_THINKING_MODE", "KB_DASHSCOPE_RERANK_ENABLED"):
        monkeypatch.delenv(var, raising=False)


def test_thinking_budget_counts_papers_not_chunks_and_preserves_answer_room(monkeypatch):
    assert _deep("What is the score?", ["A/b", "a\\b", ""]).answer_thinking_budget == 512
    assert _deep("Why?", ["one"]).answer_thinking_budget == 1024
    assert _deep("比较训练集", ["one", "two"]).answer_thinking_budget == 1536
    assert _deep("Compare and explain limitations", ["1", "2", "3"]).answer_thinking_budget == 2048
    assert _deep("Compare and explain limitations", ["1", "2", "3"], max_tokens=2400).answer_thinking_budget == 1536
    monkeypatch.setenv("KB_DEEP_THINKING_BUDGET_MAX", "720")
    assert _deep("为何有差异", ["one", "two"]).answer_thinking_budget == 720
    monkeypatch.setenv("KB_DEEPSEEK_THINKING_MODE", "disabled")
    assert _deep("为何有差异", ["one", "two"]).answer_thinking_budget is None


def test_fast_vision_and_other_endpoints_are_unchanged():
    assert _deep("why?", ["one"], has_images=True).answer_thinking_budget is None
    original = _settings()
    assert apply_answer_budget(original, mode="fast", prompt="test", max_tokens=4096, hits=[]) is original
    for endpoint in ("https://api.deepseek.com", "https://dashscope.aliyuncs.com.example.com", "http://localhost"):
        other = replace(original, text_base_url=endpoint, deepseek_thinking_mode="enabled")
        assert apply_answer_budget(other, mode="deep", prompt="compare", max_tokens=4096, hits=[]) is other
    deep = _deep("score", ["one"])
    assert _deepseek_completion_extra_body(deep, route_kind="text", model="qwen4-max", max_tokens=2400) == {
        "enable_thinking": True, "thinking_budget": 512}
    assert _deepseek_completion_extra_body(deep, route_kind="text", model="qwen4-max", max_tokens=500) == {
        "enable_thinking": False}
    assert original.answer_thinking_budget is None


def test_one_meter_per_turn_explicit_usage_only_and_no_late_updates():
    @measured_turn
    def work(i):
        with measure_phase("generation"):
            phase = active_phase()
            phase.record({"input_token_count": i, "output_token_count": 0, "password": 2})
        phase.record({"input_token_count": 9999})
        return AgentTrace().to_dict()["phase_metrics"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        metrics = list(pool.map(work, range(14)))
    for i, m in enumerate(metrics):
        assert m["generation"]["input_token_count"] == i
        assert m["generation"]["output_token_count"] == 0
        assert m["generation"]["calls"] == 1
        assert m["visual"]["elapsed_ms"] is None
        assert "password" not in str(m)
    assert not phase_metrics() and "phase_metrics" not in AgentTrace().to_dict()


def test_retries_without_usage_are_partial_not_a_cost_estimate():
    @measured_turn
    def demo():
        start_phase("visual")
        active_phase().record({}, failed=True)
        active_phase().record({"total_token_count": 20})
        end_phase()
        return finish_trace({}, status="done")["phase_metrics"]["visual"]
    metrics = demo()
    assert metrics["calls"] == 2 and metrics["failed_calls"] == 1 and metrics["usage_calls"] == 1
    assert "total_token_count" not in metrics and metrics["elapsed_ms"] >= 0


def test_provider_rerank_usage_does_not_count_toward_retrieval(monkeypatch):
    response = {"usage": {"total_tokens": 46}, "results": [
        {"index": i, "relevance_score": 0.2 * (i + 1)} for i in range(4)]}
    monkeypatch.setattr("kb.dashscope_reranker.urllib.request.urlopen",
                        lambda *a, **k: BytesIO(json.dumps(response).encode()))

    @measured_turn
    def turn():
        with measure_phase("retrieval"):
            _, trace = maybe_rerank_hits_with_dashscope(
                "test query", [{"text": "private " + str(i), "score": 9 - i} for i in range(4)],
                settings_obj=_settings(), explicit_enabled=True)
            assert trace["applied"]
        return phase_metrics()
    result = turn()
    assert result["retrieval"]["calls"] == 0
    assert result["rerank"]["total_token_count"] == 46
    assert "input_token_count" not in result["rerank"]
    assert "private" not in str(result) and "test query" not in str(result)


def test_stream_thread_reports_actual_usage_and_budget_once():
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        event = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="final answer"))])
        final = SimpleNamespace(usage={"prompt_tokens": 123, "completion_tokens": 24}, choices=[])
        return iter([event, final])

    @measured_turn
    def demo():
        llm = DeepSeekChat.__new__(DeepSeekChat)
        llm._settings = _deep("Score?", ["one"])
        llm._text_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        llm._vision_client = None
        with measure_phase("generation"):
            assert "".join(llm.chat_stream([{"role": "user", "content": "secret"}], max_tokens=2400)) == "final answer"
        return phase_metrics()["generation"]
    row = demo()
    assert row["thinking_budget"] == 512 and row["calls"] == 1 and row["total_token_count"] == 147
    assert requests[0]["stream_options"] == {"include_usage": True}
    assert requests[0]["extra_body"]["thinking_budget"] == 512
    assert "secret" not in str(row)


def test_exception_does_not_leak_active_turn():
    @measured_turn
    def demo():
        start_phase("retrieval")
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError):
        demo()
    assert active_phase() is None and phase_metrics() == {}
