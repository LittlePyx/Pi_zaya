from __future__ import annotations

import hashlib
import os
import queue
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator, Optional

from .config import Settings
from .turn_performance import active_phase
from .model_call_observability import (
    extract_provider_token_usage,
    record_model_call_observation,
)

if TYPE_CHECKING:
    from openai import OpenAI

_AUTH_ERROR_TEXT_RE = re.compile(
    r"(?:invalid_api_key|authentication_error|incorrect\s+api\s+key|"
    r"\b(?:401|403)\b[^\n]{0,100}\b(?:auth|api[ _-]?key|unauthorized|forbidden)\b)",
    re.IGNORECASE,
)
_AUTH_FAILURE_CACHE_TTL_S = 45.0
_AUTH_FAILURE_CACHE_LOCK = threading.Lock()
_AUTH_FAILURE_CACHE: dict[tuple[str, str, str], tuple[float, str, int]] = {}


class CachedLLMAuthenticationError(RuntimeError):
    """Fast-fail wrapper for a recently verified upstream HTTP 401/403 key failure."""

    def __init__(self, message: str, *, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def clear_llm_auth_failure_cache() -> None:
    with _AUTH_FAILURE_CACHE_LOCK:
        _AUTH_FAILURE_CACHE.clear()


def get_cached_llm_auth_failure(
    *,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> dict[str, Any] | None:
    cache_key = _auth_cache_key(api_key, base_url, model)
    if cache_key is None:
        return None
    now = time.monotonic()
    with _AUTH_FAILURE_CACHE_LOCK:
        entry = _AUTH_FAILURE_CACHE.get(cache_key)
        if entry is None:
            return None
        expires_at, message, status_code = entry
        if now >= expires_at:
            _AUTH_FAILURE_CACHE.pop(cache_key, None)
            return None
    return {
        "ok": False,
        "error": message,
        "error_type": "authentication_failed",
        "status_code": int(status_code),
    }


def is_permanent_llm_auth_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    from openai import AuthenticationError

    if isinstance(exc, (AuthenticationError, CachedLLMAuthenticationError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in {401, 403}:
        return True
    name = type(exc).__name__.lower()
    if "authentication" in name or "permissiondenied" in name:
        return True
    return bool(_AUTH_ERROR_TEXT_RE.search(str(exc or "")))


def _auth_cache_key(api_key: str | None, base_url: str | None, model: str | None) -> tuple[str, str, str] | None:
    raw_key = str(api_key or "").strip()
    if not raw_key:
        return None
    key_hash = hashlib.sha256(raw_key.encode("utf-8", errors="ignore")).hexdigest()[:16]
    norm_url = str(base_url or "").strip().rstrip("/").lower()
    norm_model = str(model or "").strip().lower()
    return (key_hash, norm_url, norm_model)


def _check_cached_auth_failure(
    *,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> None:
    cache_key = _auth_cache_key(api_key, base_url, model)
    if cache_key is None:
        return
    now = time.monotonic()
    with _AUTH_FAILURE_CACHE_LOCK:
        entry = _AUTH_FAILURE_CACHE.get(cache_key)
        if entry is None:
            return
        expires_at, message, status_code = entry
        if now >= expires_at:
            _AUTH_FAILURE_CACHE.pop(cache_key, None)
            return
    raise CachedLLMAuthenticationError(message, status_code=status_code)


def _record_auth_failure_if_sdk_status(
    exc: BaseException,
    *,
    is_real_sdk_client: bool,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> None:
    if not is_real_sdk_client:
        return
    from openai import APIStatusError, AuthenticationError

    status_code = getattr(exc, "status_code", None)
    if not (isinstance(exc, (AuthenticationError, APIStatusError)) and status_code in {401, 403}):
        return
    cache_key = _auth_cache_key(api_key, base_url, model)
    if cache_key is None:
        return
    with _AUTH_FAILURE_CACHE_LOCK:
        _AUTH_FAILURE_CACHE[cache_key] = (
            time.monotonic() + _AUTH_FAILURE_CACHE_TTL_S,
            str(exc)[:320],
            int(status_code),
        )


def _stream_user_visible_probe(text: str) -> str:
    """Project raw provider output onto the text the optimistic UI can show."""

    from kb.generation_state_runtime import (
        _strip_empty_citation_bracket_fragments,
        _strip_internal_generation_markers,
    )

    cleaned = _strip_internal_generation_markers(str(text or ""))
    cleaned = re.sub(
        r"\[\[?\s*CITE\s*:[^\]\n]*\]?\]",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\[\[?\s*(?:CITE)?\s*:?[A-Za-z0-9_:-]*$", "", cleaned, flags=re.IGNORECASE)
    return _strip_empty_citation_bracket_fragments(cleaned).strip()


def _has_multimodal_content(messages: list[dict]) -> bool:
    for msg in list(messages or []):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = str(part.get("type") or "").strip().lower()
            if part_type in {"image_url", "input_image", "image"}:
                return True
    return False


def _deepseek_completion_extra_body(
    settings: object,
    *,
    route_kind: str,
    model: str,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Select thinking mode for official DeepSeek and DashScope thinking models."""

    rk = str(route_kind or "").strip().lower()
    base_url = str(
        getattr(settings, "vision_base_url" if rk == "vision" else "text_base_url", "") or ""
    ).strip().lower()
    model_low = str(model or "").strip().lower()
    configured = str(getattr(settings, "deepseek_thinking_mode", "") or "").strip().lower()
    env_override = str(os.environ.get("KB_DEEPSEEK_THINKING_MODE", "") or "").strip().lower()
    if env_override in {"enabled", "disabled"}:
        configured = env_override

    if "dashscope.aliyuncs.com" in base_url:
        is_dashscope_thinking_model = model_low.startswith(
            ("deepseek-", "qwen4-", "qwen3.8-", "qwen3.7-", "glm-5", "kimi-k3")
        ) or ("/deepseek-" in model_low)
        if not is_dashscope_thinking_model:
            return {}
        if rk == "vision" or (max_tokens is not None and int(max_tokens) <= 600):
            return {"enable_thinking": False}
        if configured == "enabled":
            budget = getattr(settings, "answer_thinking_budget", None) if model_low.startswith("qwen4-") else None
            return {"enable_thinking": True, "thinking_budget": int(budget or 1024)}
        if configured == "disabled":
            return {"enable_thinking": False}
        if "flash" in model_low:
            return {"enable_thinking": False}
        return {"enable_thinking": True, "thinking_budget": 1024}

    if rk != "text" or "api.deepseek.com" not in base_url:
        return {}
    if model_low not in {
        "deepseek-v4-flash",
        "deepseek-v4.1-flash",
        "deepseek-v4-pro",
        "deepseek-chat",
        "deepseek-reasoner",
    }:
        return {}
    if configured not in {"enabled", "disabled"}:
        configured = (
            "enabled"
            if model_low in {"deepseek-v4-pro", "deepseek-reasoner"}
            else "disabled"
        )
    return {"thinking": {"type": configured}}


def _plain_annotation(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        raw = value
    elif hasattr(value, "model_dump"):
        try:
            raw = value.model_dump()
        except Exception:
            raw = {}
    else:
        raw = {}
        for key in ("type", "url", "title", "start_index", "end_index", "url_citation"):
            item = getattr(value, key, None)
            if item is not None:
                raw[key] = item
    if not isinstance(raw, dict) or not raw:
        return None
    citation = raw.get("url_citation") if isinstance(raw.get("url_citation"), dict) else raw
    return {
        "type": str(raw.get("type") or "").strip(),
        "url": str(citation.get("url") or "").strip(),
        "title": str(citation.get("title") or "").strip(),
        "start_index": citation.get("start_index", raw.get("start_index")),
        "end_index": citation.get("end_index", raw.get("end_index")),
    }


def _plain_annotations(message: Any) -> list[dict[str, Any]]:
    annotations = getattr(message, "annotations", None)
    if annotations is None and isinstance(message, dict):
        annotations = message.get("annotations")
    out: list[dict[str, Any]] = []
    for item in list(annotations or []):
        row = _plain_annotation(item)
        if row and (row.get("url") or row.get("title")):
            out.append(row)
    return out[:12]


class DeepSeekChat:
    def __init__(self, settings: Settings) -> None:
        if not settings.text_api_key and not getattr(settings, "agent_web_search_api_key", None):
            raise RuntimeError(
                "缺少 QWEN_API_KEY / DEEPSEEK_API_KEY（或 OPENAI_API_KEY）。请先在环境变量里设置，再启动 UI/脚本。"
            )
        from openai import OpenAI

        self._settings = settings
        self._text_client = (
            OpenAI(api_key=settings.text_api_key, base_url=settings.text_base_url, max_retries=0)
            if settings.text_api_key
            else None
        )
        if settings.auto_route:
            self._vision_client = OpenAI(
                api_key=settings.vision_api_key,
                base_url=settings.vision_base_url,
                max_retries=0,
            )
        else:
            self._vision_client = self._text_client

    # ------------------------------------------------------------------
    # Backward-compatible accessors (existing code may read these).
    # ------------------------------------------------------------------
    @property
    def _client(self) -> OpenAI:
        if self._text_client is None:
            raise RuntimeError("Text model API key is not configured.")
        return self._text_client

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------
    def _has_vision_route(self) -> bool:
        return bool(
            getattr(self._settings, "auto_route", False)
            or (
                getattr(self._settings, "vision_api_key", None)
                and str(getattr(self._settings, "vision_model", "") or "").strip()
            )
        )

    def _select_model(self, messages: list[dict]) -> tuple[OpenAI, str]:
        if self._has_vision_route() and _has_multimodal_content(messages) and self._vision_client is not None:
            return self._vision_client, self._settings.vision_model
        if self._text_client is None:
            raise RuntimeError("Text model API key is not configured.")
        return self._text_client, self._settings.text_model

    # ------------------------------------------------------------------
    # Timeout guard  (deprecated — the SDK timeout is reliable on its own)
    # ------------------------------------------------------------------

    def _create_with_guard_timeout(self, *, client: OpenAI, **kwargs):
        # The native SDK timeout mechanism is reliable.  We previously used a
        # guard-thread wrapper here, but that caused httpx connection-pool
        # corruption when the client was created on the main thread and invoked
        # from the guard thread — the API call would succeed but return empty
        # content.  Delegate to the SDK's own timeout instead.
        return client.chat.completions.create(**kwargs)

    # ------------------------------------------------------------------
    # Chat (non-streaming)
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 1200,
        *,
        timeout_s: float | None = None,
        max_retries: int | None = None,
    ) -> str:
        from openai import OpenAI

        client, model = self._select_model(messages)
        request_timeout_s = float(timeout_s) if timeout_s is not None else float(self._settings.timeout_s)
        retry_count = int(max_retries) if max_retries is not None else int(self._settings.max_retries)
        retry_count = max(0, retry_count)
        last_err: Optional[Exception] = None
        route_kind = (
            "vision"
            if self._has_vision_route() and _has_multimodal_content(messages)
            else "text"
        )
        extra_body = _deepseek_completion_extra_body(
            self._settings,
            route_kind=route_kind,
            model=model,
            max_tokens=max_tokens,
        )
        is_real_sdk_client = isinstance(client, OpenAI)
        route_api_key = (
            self._settings.vision_api_key if route_kind == "vision" else self._settings.text_api_key
        )
        route_base_url = (
            self._settings.vision_base_url if route_kind == "vision" else self._settings.text_base_url
        )
        for attempt in range(retry_count + 1):
            started_at = time.monotonic()
            resp = None
            try:
                if is_real_sdk_client:
                    _check_cached_auth_failure(
                        api_key=route_api_key,
                        base_url=route_base_url,
                        model=model,
                    )
                request_kwargs = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": request_timeout_s,
                }
                if extra_body:
                    request_kwargs["extra_body"] = extra_body
                    if meter := active_phase():
                        meter.note_budget(extra_body.get("thinking_budget"))
                resp = self._create_with_guard_timeout(
                    client=client,
                    **request_kwargs,
                )
                text = (resp.choices[0].message.content or "").strip()
                record_model_call_observation(
                    route_kind=route_kind,
                    started_at=started_at,
                    outcome="completed",
                    attempt_count=attempt + 1,
                    streaming=False,
                    usage_source=resp,
                )
                return text
            except Exception as e:  # noqa: BLE001
                last_err = e
                _record_auth_failure_if_sdk_status(
                    e,
                    is_real_sdk_client=is_real_sdk_client,
                    api_key=route_api_key,
                    base_url=route_base_url,
                    model=model,
                )
                record_model_call_observation(
                    route_kind=route_kind,
                    started_at=started_at,
                    outcome="error",
                    attempt_count=attempt + 1,
                    streaming=False,
                    usage_source=resp,
                    error=e,
                )
                if attempt >= retry_count or is_permanent_llm_auth_error(e):
                    break
                time.sleep(0.6 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    def chat_with_web_search(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        if not getattr(self._settings, "agent_web_search_enabled", False):
            raise RuntimeError("Agent web search is disabled.")
        api_key = getattr(self._settings, "agent_web_search_api_key", None)
        if not api_key:
            raise RuntimeError("Agent web search API key is not configured.")
        model = str(getattr(self._settings, "agent_web_search_model", "") or "").strip()
        if not model:
            raise RuntimeError("Agent web search model is not configured.")
        base_url = str(
            getattr(self._settings, "agent_web_search_base_url", "")
            or "https://api.openai.com/v1"
        ).strip().rstrip("/")
        context_size = str(getattr(self._settings, "agent_web_search_context_size", "") or "low").strip().lower()
        if context_size not in {"low", "medium", "high"}:
            context_size = "low"
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        last_err: Optional[Exception] = None
        for attempt in range(self._settings.max_retries + 1):
            started_at = time.monotonic()
            resp = None
            try:
                resp = self._create_with_guard_timeout(
                    client=client,
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    web_search_options={"search_context_size": context_size},
                    timeout=self._settings.timeout_s,
                )
                message = resp.choices[0].message
                result = {
                    "content": (getattr(message, "content", None) or "").strip(),
                    "annotations": _plain_annotations(message),
                    "model": model,
                }
                record_model_call_observation(
                    route_kind="web_search",
                    started_at=started_at,
                    outcome="completed",
                    attempt_count=attempt + 1,
                    streaming=False,
                    usage_source=resp,
                )
                return result
            except Exception as e:  # noqa: BLE001
                last_err = e
                record_model_call_observation(
                    route_kind="web_search",
                    started_at=started_at,
                    outcome="error",
                    attempt_count=attempt + 1,
                    streaming=False,
                    usage_source=resp,
                    error=e,
                )
                if attempt >= self._settings.max_retries:
                    break
                time.sleep(0.6 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Chat (streaming)
    # ------------------------------------------------------------------
    def chat_stream(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        """
        Stream assistant output incrementally.

        Notes:
        - We only stream the final text (no chain-of-thought).
        - Multimodal messages use non-stream mode (some providers silently
          degrade images under stream=True).
        """
        if _has_multimodal_content(messages):
            text = self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)
            if text:
                yield text
            return

        client, model = self._select_model(messages)
        routes: list[tuple[OpenAI, str, float, str]] = [
            (client, model, self._primary_stream_timeout_s(), "text")
        ]
        if (
            bool(getattr(self._settings, "auto_route", False))
            and self._vision_client is not None
            and self._vision_client is not client
        ):
            routes.append(
                (
                    self._vision_client,
                    str(getattr(self._settings, "vision_model", "") or "").strip(),
                    float(self._settings.timeout_s),
                    "vision",
                )
            )

        last_err: Optional[Exception] = None
        total_timeout_s = self._stream_total_timeout_s()
        stream_started_at = time.monotonic()
        stream_deadline = stream_started_at + total_timeout_s
        # A silent primary route used to consume the complete first-token
        # allowance and then give the fallback route a fresh allowance.  With
        # two configured providers that made an answer with no visible output
        # wait roughly twice as long as the UI promise.  Keep failover, but
        # make every route share one wall-clock deadline for the first text the
        # user can actually see.
        first_visible_deadline = min(
            stream_deadline,
            stream_started_at + self._first_visible_token_total_timeout_s(),
        )
        for route_index, (route_client, route_model, route_timeout, route_kind) in enumerate(routes):
            now = time.monotonic()
            if now >= stream_deadline:
                raise TimeoutError(
                    f"LLM stream exceeded the {total_timeout_s:.1f}s total visible-output deadline"
                )
            if now >= first_visible_deadline:
                raise TimeoutError("LLM stream timed out waiting for the first visible token across provider routes")
            emitted = False
            try:
                for piece in self._stream_route_with_visible_deadlines(
                    client=route_client,
                    route_kind=route_kind,
                    model=route_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    request_timeout_s=route_timeout,
                    deadline=stream_deadline,
                    first_visible_deadline=first_visible_deadline,
                ):
                    emitted = True
                    yield piece
                return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if emitted or route_index >= len(routes) - 1:
                    raise
        if last_err is not None:
            raise last_err

    def _stream_route_with_visible_deadlines(
        self,
        *,
        client: OpenAI,
        route_kind: str,
        model: str,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        request_timeout_s: float,
        deadline: float | None = None,
        first_visible_deadline: float | None = None,
    ) -> Iterator[str]:
        """Stream one route with wall-clock deadlines for visible output.

        Provider streams may send HTTP keepalives or empty deltas indefinitely,
        so the SDK read timeout alone cannot bound the wait users see.  The
        request runs on a daemon worker and only non-empty text resets the
        visible-output deadline.
        """
        from openai import OpenAI

        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        stop = threading.Event()
        resources: dict[str, Any] = {}
        meter = active_phase()  # explicit handoff to the SDK worker thread

        def run() -> None:
            route_client = client
            owns_client = False
            started_at = time.monotonic()
            usage_counts: dict[str, int] = {}
            outcome = "completed"
            call_error: BaseException | None = None
            terminal_event: tuple[str, Any] = ("done", None)
            expired_before_request = False
            route_api_key: str | None = None
            route_base_url: str | None = None
            is_real_sdk_client = isinstance(client, OpenAI)
            try:
                # Real SDK clients are recreated inside the worker.  Sharing a
                # client created on another thread previously caused httpx pool
                # corruption after a timed-out request.  Lightweight fake
                # clients used by tests are intentionally reused.
                if is_real_sdk_client:
                    if route_kind == "vision":
                        route_api_key = self._settings.vision_api_key
                        route_base_url = self._settings.vision_base_url
                    else:
                        route_api_key = self._settings.text_api_key
                        route_base_url = self._settings.text_base_url
                    _check_cached_auth_failure(
                        api_key=route_api_key,
                        base_url=route_base_url,
                        model=model,
                    )
                    route_client = OpenAI(api_key=route_api_key, base_url=route_base_url, max_retries=0)
                    owns_client = True
                resources["client"] = route_client
                request_kwargs = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timeout": request_timeout_s,
                    "stream": True,
                }
                extra_body = _deepseek_completion_extra_body(
                    self._settings,
                    route_kind=route_kind,
                    model=model,
                    max_tokens=max_tokens,
                )
                endpoint = getattr(self._settings, "vision_base_url" if route_kind == "vision" else "text_base_url", "")
                if meter and str(endpoint).rstrip("/").lower() == "https://dashscope.aliyuncs.com/compatible-mode/v1":
                    request_kwargs["stream_options"] = {"include_usage": True}
                if extra_body:
                    request_kwargs["extra_body"] = extra_body
                    if meter:
                        meter.note_budget(extra_body.get("thinking_budget"))
                    if extra_body.get("enable_thinking") is True:
                        request_kwargs["max_tokens"] = max(int(max_tokens), 4096)
                # Worker scheduling and SDK client creation also consume the
                # shared budget. Never dispatch after the consumer has left.
                now = time.monotonic()
                if (stop.is_set() or (deadline is not None and now >= deadline)
                        or (first_visible_deadline is not None and now >= first_visible_deadline)):
                    expired_before_request = True
                    return
                resp = route_client.chat.completions.create(
                    **request_kwargs,
                )
                resources["response"] = resp
                for event in resp:
                    if stop.is_set():
                        outcome = "cancelled"
                        break
                    usage_counts.update(extract_provider_token_usage(event))
                    try:
                        choice0 = event.choices[0]
                        delta = getattr(choice0, "delta", None)
                        piece = (getattr(delta, "content", None) or "") if delta is not None else ""
                        reasoning_piece = (getattr(delta, "reasoning_content", None) or "") if delta is not None else ""
                    except Exception:
                        continue
                    if piece:
                        events.put(("piece", piece))
                    elif reasoning_piece:
                        events.put(("thinking", True))
            except Exception as exc:  # noqa: BLE001
                outcome = "error"
                call_error = exc
                _record_auth_failure_if_sdk_status(
                    exc,
                    is_real_sdk_client=is_real_sdk_client,
                    api_key=route_api_key,
                    base_url=route_base_url,
                    model=model,
                )
                terminal_event = ("error", exc)
            finally:
                if not expired_before_request:
                    record_model_call_observation(
                        route_kind=route_kind,
                        started_at=started_at,
                        outcome=outcome,
                        attempt_count=1,
                        streaming=True,
                        usage_source=usage_counts,
                        meter=meter,
                        error=call_error,
                    )
                if owns_client:
                    try:
                        route_client.close()
                    except Exception:
                        pass
                events.put(terminal_event)

        worker = threading.Thread(target=run, name=f"llm-stream-{route_kind}", daemon=True)
        worker.start()
        emitted = False
        stream_started_at = time.monotonic()
        last_visible_at = stream_started_at
        raw_probe = ""
        visible_probe = ""
        pending_pieces: list[str] = []
        total_timeout_s = self._stream_total_timeout_s()
        absolute_deadline = (
            float(deadline)
            if deadline is not None
            else stream_started_at + total_timeout_s
        )
        try:
            while True:
                visible_timeout_s = (
                    self._stream_idle_timeout_s()
                    if emitted
                    else self._first_visible_token_timeout_s()
                )
                remaining_total_s = absolute_deadline - time.monotonic()
                if remaining_total_s <= 0:
                    raise TimeoutError(
                        f"LLM stream exceeded the {total_timeout_s:.1f}s total visible-output deadline"
                    )
                remaining_visible_s = visible_timeout_s - (time.monotonic() - last_visible_at)
                remaining_first_visible_s = (
                    float(first_visible_deadline) - time.monotonic()
                    if (not emitted and first_visible_deadline is not None)
                    else None
                )
                if remaining_first_visible_s is not None and remaining_first_visible_s <= 0:
                    raise TimeoutError(
                        "LLM stream timed out waiting for the first visible token across provider routes"
                    )
                if remaining_visible_s <= 0:
                    phase = "idle visible output" if emitted else "first visible token"
                    raise TimeoutError(
                        f"LLM stream timed out waiting for {phase} after {visible_timeout_s:.1f}s"
                    )
                try:
                    wait_s = min(remaining_visible_s, remaining_total_s)
                    if remaining_first_visible_s is not None:
                        wait_s = min(wait_s, remaining_first_visible_s)
                    kind, payload = events.get(timeout=wait_s)
                except queue.Empty as exc:
                    if time.monotonic() >= absolute_deadline:
                        raise TimeoutError(
                            f"LLM stream exceeded the {total_timeout_s:.1f}s total visible-output deadline"
                        ) from exc
                    if (
                        not emitted
                        and first_visible_deadline is not None
                        and time.monotonic() >= float(first_visible_deadline)
                    ):
                        raise TimeoutError(
                            "LLM stream timed out waiting for the first visible token across provider routes"
                        ) from exc
                    phase = "idle visible output" if emitted else "first visible token"
                    raise TimeoutError(
                        f"LLM stream timed out waiting for {phase} after {visible_timeout_s:.1f}s"
                    ) from exc
                received_at = time.monotonic()
                if received_at >= absolute_deadline:
                    raise TimeoutError(
                        f"LLM stream exceeded the {total_timeout_s:.1f}s total visible-output deadline"
                    )
                if not emitted and first_visible_deadline is not None and received_at >= float(first_visible_deadline):
                    raise TimeoutError(
                        "LLM stream timed out waiting for the first visible token across provider routes"
                    )
                if received_at - last_visible_at >= visible_timeout_s:
                    phase = "idle visible output" if emitted else "first visible token"
                    raise TimeoutError(
                        f"LLM stream timed out waiting for {phase} after {visible_timeout_s:.1f}s"
                    )
                if kind == "piece":
                    piece = str(payload)
                    raw_probe += piece
                    next_visible_probe = _stream_user_visible_probe(raw_probe)
                    visible_changed = bool(next_visible_probe) and next_visible_probe != visible_probe
                    if visible_changed:
                        visible_probe = next_visible_probe
                        last_visible_at = time.monotonic()
                    if not emitted:
                        pending_pieces.append(piece)
                        if not visible_changed:
                            continue
                        emitted = True
                        for pending_piece in pending_pieces:
                            yield pending_piece
                        pending_pieces.clear()
                    else:
                        # Downstream SSE sanitation suppresses any incomplete
                        # protocol tail; it must not reset the visible-idle
                        # clock until the projected user text actually grows.
                        yield piece
                elif kind == "thinking":
                    last_visible_at = received_at
                    if first_visible_deadline is not None:
                        first_visible_deadline = min(
                            absolute_deadline,
                            max(float(first_visible_deadline), received_at + visible_timeout_s),
                        )
                elif kind == "done":
                    if not emitted:
                        raise RuntimeError("LLM stream completed without user-visible output")
                    return
                elif kind == "error":
                    raise payload
        finally:
            stop.set()
            for name in ("response", "client"):
                resource = resources.get(name)
                close = getattr(resource, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

    def _is_deep_thinking_enabled(self) -> bool:
        return (
            str(getattr(self._settings, "deepseek_thinking_mode", "") or "")
            .strip()
            .lower()
            == "enabled"
        )

    def _primary_stream_timeout_s(self) -> float:
        default_s = "55" if self._is_deep_thinking_enabled() else "25"
        configured = str(os.environ.get("KB_LLM_PRIMARY_STREAM_TIMEOUT_S", default_s) or default_s).strip()
        try:
            timeout_s = float(configured)
        except Exception:
            timeout_s = float(default_s)
        return max(8.0, min(float(self._settings.timeout_s), timeout_s))

    def _first_visible_token_timeout_s(self) -> float:
        default_s = "25" if self._is_deep_thinking_enabled() else "12"
        configured = str(os.environ.get("KB_LLM_FIRST_TOKEN_TIMEOUT_S", default_s) or default_s).strip()
        try:
            timeout_s = float(configured)
        except Exception:
            timeout_s = float(default_s)
        return max(3.0, min(float(self._settings.timeout_s), timeout_s))

    def _first_visible_token_total_timeout_s(self) -> float:
        default_s = "35" if self._is_deep_thinking_enabled() else "18"
        cap_s = 60.0 if self._is_deep_thinking_enabled() else 35.0
        configured = str(
            os.environ.get("KB_LLM_FIRST_TOKEN_TOTAL_TIMEOUT_S", default_s) or default_s
        ).strip()
        try:
            timeout_s = float(configured)
        except Exception:
            timeout_s = float(default_s)
        return max(6.0, min(cap_s, timeout_s))

    def _stream_idle_timeout_s(self) -> float:
        configured = str(os.environ.get("KB_LLM_STREAM_IDLE_TIMEOUT_S", "25") or "25").strip()
        try:
            timeout_s = float(configured)
        except Exception:
            timeout_s = 25.0
        return max(8.0, min(float(self._settings.timeout_s), timeout_s))

    def _stream_total_timeout_s(self) -> float:
        default_s = "95" if self._is_deep_thinking_enabled() else "35"
        cap_s = max(60.0, min(120.0, float(self._settings.timeout_s))) if self._is_deep_thinking_enabled() else 60.0
        configured = str(os.environ.get("KB_LLM_STREAM_TOTAL_TIMEOUT_S", default_s) or default_s).strip()
        try:
            timeout_s = float(configured)
        except Exception:
            timeout_s = float(default_s)
        return max(12.0, min(cap_s, timeout_s))
