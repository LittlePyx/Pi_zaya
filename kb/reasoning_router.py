from __future__ import annotations

from dataclasses import is_dataclass, replace
from typing import Any
import os
import re
from urllib.parse import urlsplit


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


_COMPARE = re.compile(
    r"比较|对比|差异|异同|权衡|交叉|矛盾|反驳|证伪|"
    r"\b(?:compar\w*|contrast\w*|differ\w*|versus|vs|trade[- ]?offs?|contradict\w*|refut\w*)\b", re.I,
)
_REASON = re.compile(
    r"为什么|为何|如何|推导|因果|解释|局限|假设|复核|核验|边界|不确定|"
    r"\b(?:why|how|derive|explain|limitations?|assumptions?|verify|uncertaint\w*)\b", re.I,
)


def _paper_count(hits: list[dict]) -> int:
    sources = set()
    for hit in hits or []:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        key = str(meta.get("source_path") or hit.get("source_path") or meta.get("doc_id")
                  or hit.get("doc_id") or "").strip()
        if key:
            sources.add(key.replace("\\", "/").casefold())
    return len(sources)


def apply_answer_budget(settings: Any, *, mode: str, prompt: str, hits: list[dict],
                        max_tokens: int, has_images: bool = False) -> Any:
    """Set a request-local upper bound only on the supported deep text route."""
    if (mode != "deep" or has_images or max_tokens <= 768 or not is_dataclass(settings)
            or not hasattr(settings, "answer_thinking_budget")
            or getattr(settings, "deepseek_thinking_mode", "") != "enabled"
            or os.getenv("KB_DEEPSEEK_THINKING_MODE", "").strip().lower() == "disabled"):
        return settings
    if not str(settings.text_model or "").lower().startswith("qwen4-"):
        return settings
    try:
        if urlsplit(str(settings.text_base_url)).hostname != "dashscope.aliyuncs.com":
            return settings
    except ValueError:
        return settings
    text = " ".join(str(prompt or "").split())
    count = _paper_count(hits)
    compare = bool(_COMPARE.search(text))
    reasoning = bool(_REASON.search(text))
    multipart = len(re.findall(r"[?？;；]|(?:^|\s)\d+[.)、]", text)) >= 2 or len(text) >= 160
    complexity = int(compare) + int(reasoning) + int(multipart)
    score = min(count - 1, 2) if count else 0
    # A direct fact question should not be expensive just because extra sources
    # were present. Reserve the largest budgets for synthesis across papers.
    tier = min(3, complexity + score) if complexity else min(1, score)
    try:
        configured = int(os.environ.get("KB_DEEP_THINKING_BUDGET_MAX", "") or 2048)
    except ValueError:
        configured = 2048
    cap = min(2048, configured if configured > 0 else 2048)
    if settings.answer_thinking_budget and settings.answer_thinking_budget > 0:
        cap = min(cap, settings.answer_thinking_budget)
    reserve = (max_tokens - 768) // 256 * 256 if max_tokens >= 1024 else max_tokens - 768
    return replace(settings, answer_thinking_budget=min((512, 1024, 1536, 2048)[tier], cap, reserve))
