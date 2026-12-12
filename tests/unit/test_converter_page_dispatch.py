from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

from kb.converter import page_dispatch, pipeline_vision_direct
from kb.converter.config import ConvertConfig
from kb.converter.llm_worker import LLMWorker
from kb.converter.page_dispatch import ProviderPressure, page_window


def test_simultaneous_pressure_events_reduce_once_and_require_stable_recovery():
    now = [0]
    pressure = ProviderPressure(clock=lambda: now[0])
    assert pressure.capacity(8) == 8
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(pressure.failure, ["rate_limited"] * 12))
    assert pressure.capacity(8) == 4
    for _ in range(10):
        pressure.success()
    assert pressure.capacity(8) == 4
    now[0] = 13
    pressure.success()
    pressure.success()
    assert pressure.capacity(8) == 4
    pressure.success()
    assert pressure.capacity(8) == 5
    pressure.failure("timeout")
    assert pressure.capacity(8) == 4
    now[0] += 7
    for _ in range(20):
        pressure.success()
    assert pressure.capacity(8) == 8
    pressure.failure("auth_failed")
    assert pressure.capacity(8) == 8


def test_respect_upstream_and_memory_limits_including_nonzero_floor(monkeypatch, tmp_path):
    worker = LLMWorker(ConvertConfig(
        pdf_path=tmp_path / "a.pdf", out_dir=tmp_path, llm=None, translate_zh=False,
        start_page=0, end_page=-1, skip_existing=False, keep_debug=False,
    ))
    worker._global_llm_gate = None
    monkeypatch.setattr(page_dispatch, "available_memory_bytes", lambda: None)
    assert page_window(worker, ceiling=6, dpi=220) == 6
    worker._record_global_llm_failure(RuntimeError("HTTP 429"))
    assert page_window(worker, ceiling=6, dpi=220) == 3
    monkeypatch.setattr(worker, "get_global_llm_inflight_snapshot", lambda: {"effective_limit": 2})
    assert page_window(worker, ceiling=6, dpi=220) == 2
    monkeypatch.setattr(page_dispatch, "available_memory_bytes", lambda: 0)
    assert page_window(worker, ceiling=6, dpi=220) == 1
    monkeypatch.setattr(page_dispatch, "available_memory_bytes", lambda: 900 * 1024**2)
    assert page_window(None, ceiling=10, dpi=220) == 3
    assert page_window(None, ceiling=10, dpi=600) == 1


def test_dispatch_is_bounded_resumes_and_preserves_cached_pages(tmp_path, monkeypatch):
    submitted = []
    batch_sizes = []
    memory = [2**32]
    saved = []
    worker = SimpleNamespace(page_pressure=ProviderPressure(), get_llm_max_inflight=lambda: 4)
    converter = SimpleNamespace(
        cfg=SimpleNamespace(start_page=0, end_page=-1),
        llm_worker=worker, _page_cache_hits={1: "cached"},
        _page_cache=SimpleNamespace(store_page=lambda i, *a, **k: saved.append(i)),
        _get_speed_mode_config=lambda *a: {"max_parallel_pages": 4, "dpi": 220, "max_inflight": 4},
    )

    class ImmediateExecutor:
        def __init__(self, max_workers):
            assert max_workers == 4

        def submit(self, func, i):
            submitted.append(i)
            f = Future()
            f.set_result(func(i))
            return f

        def shutdown(self, **kwargs):
            return None

    def observed_wait(pending, **kwargs):
        batch_sizes.append(len(pending))
        memory[0] = 1 if len(batch_sizes) == 1 else 2**32
        return pending, set()

    fake_doc = SimpleNamespace(load_page=lambda i: i, close=lambda: None)
    monkeypatch.setattr(pipeline_vision_direct, "fitz", SimpleNamespace(Matrix=lambda *a: a, open=lambda *a: fake_doc))
    monkeypatch.setattr(pipeline_vision_direct, "process_vision_direct_page", lambda *a, **kw: str(kw["page_index"]))
    monkeypatch.setattr(page_dispatch, "available_memory_bytes", lambda: memory[0])
    monkeypatch.setenv("KB_PDF_LLM_PAGE_WORKERS", "9")
    monkeypatch.setenv("KB_LLM_MAX_INFLIGHT", "4")
    monkeypatch.delenv("KB_PDF_VISION_DPI", raising=False)
    monkeypatch.setattr("concurrent.futures.ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr("concurrent.futures.wait", observed_wait)
    results = pipeline_vision_direct.process_batch_vision_direct(converter, list(range(13)), tmp_path / "a.pdf", tmp_path)
    assert results == ["cached" if i == 1 else str(i) for i in range(13)]
    assert batch_sizes == [4, 1, 4, 3]
    assert submitted == saved == [i for i in range(13) if i != 1]
