from __future__ import annotations

import time

from kb.llm import DeepSeekChat


class _FakeSettings:
    text_api_key = "test-key"
    text_base_url = "https://example.com/v1"
    text_model = "deepseek-chat"
    vision_api_key = "test-key"
    vision_base_url = "https://example.com/v1"
    vision_model = "qwen3-vl-plus"
    timeout_s = 5.0
    max_retries = 0
    auto_route = False


class _FakeDelta:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeEvent:
    def __init__(self, content: str) -> None:
        self.choices = [type("Choice", (), {"delta": _FakeDelta(content)})()]


class _FakeCompletions:
    def __init__(self, *, error: Exception | None = None, pieces: list[str] | None = None) -> None:
        self.error = error
        self.pieces = list(pieces or [])
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.error is not None:
            raise self.error
        return [_FakeEvent(piece) for piece in self.pieces]


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = type("Chat", (), {"completions": completions})()


def test_chat_stream_falls_back_to_chat_for_multimodal():
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _FakeSettings()
    ds._text_client = None
    ds._vision_client = None

    called = {"chat": 0}

    def _fake_chat(messages, temperature=0.2, max_tokens=1200):
      called["chat"] += 1
      return "ok"

    ds.chat = _fake_chat  # type: ignore[method-assign]

    out = list(ds.chat_stream(messages=[{
      "role": "user",
      "content": [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
      ],
    }]))

    assert out == ["ok"]
    assert called["chat"] == 1


def test_chat_stream_uses_secondary_provider_when_primary_fails_before_output(monkeypatch):
    settings = _FakeSettings()
    settings.auto_route = True
    settings.timeout_s = 60.0
    primary_completions = _FakeCompletions(error=ConnectionError("primary unavailable"))
    secondary_completions = _FakeCompletions(pieces=["fallback", " answer"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = settings
    ds._text_client = _FakeClient(primary_completions)
    ds._vision_client = _FakeClient(secondary_completions)
    monkeypatch.setenv("KB_LLM_PRIMARY_STREAM_TIMEOUT_S", "18")

    out = list(ds.chat_stream(messages=[{"role": "user", "content": "hello"}]))

    assert out == ["fallback", " answer"]
    assert primary_completions.calls[0]["model"] == "deepseek-chat"
    assert primary_completions.calls[0]["timeout"] == 18.0
    assert secondary_completions.calls[0]["model"] == "qwen3-vl-plus"
    assert secondary_completions.calls[0]["timeout"] == 60.0


def test_chat_stream_does_not_switch_provider_after_partial_output():
    class _PartialFailureCompletions(_FakeCompletions):
        def create(self, **kwargs):
            self.calls.append(dict(kwargs))

            def events():
                yield _FakeEvent("partial")
                raise ConnectionError("stream interrupted")

            return events()

    settings = _FakeSettings()
    settings.auto_route = True
    primary_completions = _PartialFailureCompletions()
    secondary_completions = _FakeCompletions(pieces=["duplicate"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = settings
    ds._text_client = _FakeClient(primary_completions)
    ds._vision_client = _FakeClient(secondary_completions)

    iterator = ds.chat_stream(messages=[{"role": "user", "content": "hello"}])
    assert next(iterator) == "partial"
    try:
        next(iterator)
    except ConnectionError:
        pass
    else:
        raise AssertionError("partial stream failure should propagate")
    assert secondary_completions.calls == []


def test_chat_stream_falls_back_when_primary_has_no_visible_token(monkeypatch):
    class _SlowCompletions(_FakeCompletions):
        def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            time.sleep(0.12)
            return [_FakeEvent("too late")]

    settings = _FakeSettings()
    settings.auto_route = True
    primary_completions = _SlowCompletions()
    secondary_completions = _FakeCompletions(pieces=["timely", " fallback"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = settings
    ds._text_client = _FakeClient(primary_completions)
    ds._vision_client = _FakeClient(secondary_completions)
    monkeypatch.setattr(ds, "_first_visible_token_timeout_s", lambda: 0.03)

    out = list(ds.chat_stream(messages=[{"role": "user", "content": "hello"}]))

    assert out == ["timely", " fallback"]
    assert len(primary_completions.calls) == 1
    assert len(secondary_completions.calls) == 1


def test_chat_stream_does_not_count_internal_only_piece_as_visible_output():
    settings = _FakeSettings()
    settings.auto_route = True
    primary_completions = _FakeCompletions(pieces=["[[CITE:source:7]]", "   "])
    secondary_completions = _FakeCompletions(pieces=["visible fallback"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = settings
    ds._text_client = _FakeClient(primary_completions)
    ds._vision_client = _FakeClient(secondary_completions)

    out = list(ds.chat_stream(messages=[{"role": "user", "content": "hello"}]))

    assert out == ["visible fallback"]
    assert len(primary_completions.calls) == 1
    assert len(secondary_completions.calls) == 1


def test_chat_stream_stops_after_total_visible_output_deadline(monkeypatch):
    class _DripCompletions(_FakeCompletions):
        def create(self, **kwargs):
            self.calls.append(dict(kwargs))

            def events():
                for _ in range(20):
                    time.sleep(0.02)
                    yield _FakeEvent("x")

            return events()

    settings = _FakeSettings()
    settings.auto_route = False
    completions = _DripCompletions()
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = settings
    ds._text_client = _FakeClient(completions)
    ds._vision_client = None
    monkeypatch.setattr(ds, "_stream_total_timeout_s", lambda: 0.07)

    iterator = ds.chat_stream(messages=[{"role": "user", "content": "hello"}])
    pieces: list[str] = []
    try:
        pieces.extend(iterator)
    except TimeoutError as exc:
        assert "total visible-output deadline" in str(exc)
    else:
        raise AssertionError("a continuously dripping stream must still respect the total deadline")

    assert pieces
    assert len(pieces) < 20


def _check_shared_deadline(monkeypatch, *, first_token: bool, pause: bool = False):
    import queue
    from types import SimpleNamespace

    import pytest
    import kb.llm as llm_module

    # Exercise both real route workers and the actual queue timeout selected
    # by the consumer. A scheduler pause on CI must not determine which
    # deadline expired first. Model each response as arriving after 60 ms.
    now = 0.0
    waits = []

    class DelayedDelivery(queue.Queue):
        def get(self, *, timeout):
            nonlocal now
            event = super().get(timeout=5)  # watchdog for a broken worker only
            waits.append(timeout)
            if pause or timeout <= 0.06:
                now += 0.09 if pause else timeout
                raise queue.Empty
            now += 0.06
            return event

    monkeypatch.setattr(llm_module, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(llm_module, "queue", SimpleNamespace(Queue=DelayedDelivery, Empty=queue.Empty))
    primary = _FakeCompletions(pieces=["late primary"])
    secondary = _FakeCompletions(pieces=["late secondary"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _FakeSettings()
    ds._settings.auto_route = True
    ds._text_client = _FakeClient(primary)
    ds._vision_client = _FakeClient(secondary)
    monkeypatch.setattr(ds, "_first_visible_token_timeout_s", lambda: 0.05)
    monkeypatch.setattr(ds, "_first_visible_token_total_timeout_s", lambda: 0.08 if first_token else 0.3)
    monkeypatch.setattr(ds, "_stream_total_timeout_s", lambda: 0.3 if first_token else 0.08)
    expected = "first visible token across provider routes" if first_token else "total visible-output deadline"
    with pytest.raises(TimeoutError, match=expected):
        list(ds.chat_stream(messages=[{"role": "user", "content": "hello"}]))
    assert waits == pytest.approx([0.05] if pause else [0.05, 0.03])
    assert now == pytest.approx(0.09 if pause else 0.08)
    assert len(primary.calls) == 1
    assert len(secondary.calls) == (0 if pause else 1)


def test_chat_stream_routes_share_one_total_deadline(monkeypatch):
    _check_shared_deadline(monkeypatch, first_token=False)


def test_chat_stream_routes_share_one_first_visible_deadline(monkeypatch):
    _check_shared_deadline(monkeypatch, first_token=True)


def test_no_second_route_after_a_pause_consumes_the_first_token_budget(monkeypatch):
    _check_shared_deadline(monkeypatch, first_token=True, pause=True)


def test_no_second_route_after_a_pause_consumes_the_total_budget(monkeypatch):
    _check_shared_deadline(monkeypatch, first_token=False, pause=True)


def test_client_setup_cannot_dispatch_or_count_a_call_after_the_deadline(monkeypatch):
    from types import SimpleNamespace

    import pytest
    import kb.llm as llm_module

    clock = {"now": 10.0}
    observations = []

    def slow_setup(*args, **kwargs):
        clock["now"] = 12.0

    monkeypatch.setattr(llm_module, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    monkeypatch.setattr(llm_module, "_deepseek_completion_extra_body", slow_setup)
    monkeypatch.setattr(llm_module, "record_model_call_observation", lambda **kw: observations.append(kw))
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _FakeSettings()
    client = _FakeCompletions(pieces=["unexpected"])
    with pytest.raises(TimeoutError, match="first visible token across provider routes"):
        list(ds._stream_route_with_visible_deadlines(
            client=_FakeClient(client), route_kind="text", model="test", messages=[],
            temperature=0.2, max_tokens=10, request_timeout_s=10, deadline=20.0, first_visible_deadline=11.0,
        ))
    assert client.calls == observations == []


def test_queued_first_piece_cannot_cross_shared_deadline(monkeypatch):
    import queue
    from types import SimpleNamespace
    import pytest
    import kb.llm as llm_module

    clock = {"now": 1000.0}
    real_queue = queue.Queue

    class LateDeliveryQueue(real_queue):
        def get(self, **kwargs):
            event = super().get(**kwargs)
            clock["now"] = 1002.0
            return event

    monkeypatch.setattr(llm_module, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    monkeypatch.setattr(llm_module.queue, "Queue", LateDeliveryQueue)
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _FakeSettings()
    monkeypatch.setattr(ds, "_first_visible_token_timeout_s", lambda: 10.0)
    monkeypatch.setattr(ds, "_stream_total_timeout_s", lambda: 100.0)
    with pytest.raises(TimeoutError, match="first visible token across provider routes"):
        list(ds._stream_route_with_visible_deadlines(
            client=_FakeClient(_FakeCompletions(pieces=["late output"])), route_kind="text",
            model="test", messages=[], temperature=0.2, max_tokens=10,
            request_timeout_s=10, deadline=1100.0, first_visible_deadline=1001.0,
        ))


def test_chat_supports_bounded_single_attempt_retry() -> None:
    class _ResponseCompletions:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            message = type("Message", (), {"content": "bounded answer"})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice]})()

    completions = _ResponseCompletions()
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _FakeSettings()
    ds._text_client = _FakeClient(completions)  # type: ignore[arg-type]
    ds._vision_client = ds._text_client

    answer = ds.chat(
        messages=[{"role": "user", "content": "hello"}],
        timeout_s=18.0,
        max_retries=0,
    )

    assert answer == "bounded answer"
    assert len(completions.calls) == 1
    assert completions.calls[0]["timeout"] == 18.0


def test_chat_disables_hidden_thinking_for_official_deepseek_flash() -> None:
    class _OfficialFlashSettings(_FakeSettings):
        text_base_url = "https://api.deepseek.com/v1"
        text_model = "deepseek-v4-flash"
        deepseek_thinking_mode = "disabled"

    class _ResponseCompletions:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            message = type("Message", (), {"content": "fast answer"})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice]})()

    completions = _ResponseCompletions()
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _OfficialFlashSettings()
    ds._text_client = _FakeClient(completions)  # type: ignore[arg-type]
    ds._vision_client = ds._text_client

    assert ds.chat(messages=[{"role": "user", "content": "hello"}]) == "fast answer"
    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_chat_stream_disables_hidden_thinking_for_official_deepseek_flash() -> None:
    class _OfficialFlashSettings(_FakeSettings):
        text_base_url = "https://api.deepseek.com/v1"
        text_model = "deepseek-v4-flash"
        deepseek_thinking_mode = "disabled"

    completions = _FakeCompletions(pieces=["fast", " answer"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = _OfficialFlashSettings()
    ds._text_client = _FakeClient(completions)
    ds._vision_client = ds._text_client

    assert list(ds.chat_stream(messages=[{"role": "user", "content": "hello"}])) == ["fast", " answer"]
    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_chat_stream_does_not_send_deepseek_thinking_to_qwen_fallback() -> None:
    class _OfficialFlashSettings(_FakeSettings):
        text_base_url = "https://api.deepseek.com/v1"
        text_model = "deepseek-v4-flash"
        vision_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        deepseek_thinking_mode = "disabled"

    settings = _OfficialFlashSettings()
    settings.auto_route = True
    primary = _FakeCompletions(error=ConnectionError("primary unavailable"))
    secondary = _FakeCompletions(pieces=["qwen", " fallback"])
    ds = DeepSeekChat.__new__(DeepSeekChat)
    ds._settings = settings
    ds._text_client = _FakeClient(primary)
    ds._vision_client = _FakeClient(secondary)

    assert list(ds.chat_stream(messages=[{"role": "user", "content": "hello"}])) == ["qwen", " fallback"]
    assert primary.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "extra_body" not in secondary.calls[0]


def test_dashscope_thinking_models_disable_thinking_for_flash_and_vision() -> None:
    from kb.llm import _deepseek_completion_extra_body
    from kb.model_catalog import filter_discovered_models

    class _DashScopeSettings(_FakeSettings):
        text_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        vision_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        deepseek_thinking_mode = ""

    s = _DashScopeSettings()
    assert _deepseek_completion_extra_body(
        s, route_kind="text", model="deepseek-v4.1-flash", max_tokens=1400
    ) == {"enable_thinking": False}
    assert _deepseek_completion_extra_body(
        s, route_kind="vision", model="qwen4-max", max_tokens=2048
    ) == {"enable_thinking": False}
    assert _deepseek_completion_extra_body(
        s, route_kind="text", model="qwen4-max", max_tokens=128
    ) == {"enable_thinking": False}
    assert _deepseek_completion_extra_body(
        s, route_kind="text", model="qwen4-max", max_tokens=1400
    ) == {"enable_thinking": True, "thinking_budget": 1024}

    discovered_vision = [
        item["id"] for item in filter_discovered_models(["qwen4-max", "deepseek-v4.1-flash"], target="vision")
    ]
    assert discovered_vision == ["qwen4-max"]

