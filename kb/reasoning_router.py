from __future__ import annotations

from dataclasses import is_dataclass, replace
from typing import Any


def normalize_reasoning_mode(value: object) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    if raw in {"deep", "thinking", "reason", "reasoning", "pro", "max"}:
        return "deep"
    return "fast"


def _upgrade_deep_text_model(cur_model: str, base_url: str) -> str:
    model = str(cur_model or "").strip()
    low = model.lower()
    url_low = str(base_url or "").strip().lower()
    if not model:
        return model
    if "dashscope.aliyuncs.com" in url_low:
        if low in {"qwen4-max", "qwen3.8-max", "deepseek-v4-pro", "deepseek-r1", "deepseek-reasoner"} or "qwen4-max" in low:
            return model
        if low.startswith(("deepseek-", "qwen")):
            return "qwen4-max"
        return model
    if "api.deepseek.com" in url_low:
        if low in {"deepseek-chat", "deepseek-v4-flash", "deepseek-v4.1-flash"}:
            return "deepseek-v4-pro"
        return model
    return model


def resolve_answer_reasoning_settings(settings_obj: Any, reasoning_mode: object) -> Any:
    """Return per-turn answer LLM settings while keeping auxiliary calls on fast settings."""
    mode = normalize_reasoning_mode(reasoning_mode)
    if settings_obj is None or not is_dataclass(settings_obj) or mode != "deep":
        return settings_obj
    base_url = str(getattr(settings_obj, "text_base_url", "") or "").strip()
    cur_model = str(getattr(settings_obj, "text_model", "") or "").strip()
    target_model = _upgrade_deep_text_model(cur_model, base_url)
    cur_timeout = float(getattr(settings_obj, "timeout_s", 60.0) or 60.0)
    return replace(
        settings_obj,
        text_model=target_model or cur_model,
        deepseek_thinking_mode="enabled",
        timeout_s=max(cur_timeout, 110.0),
    )
