from __future__ import annotations

import os
import re


def _refs_background_llm_polish_enabled() -> bool:
    raw = str(os.environ.get("KB_REFS_BACKGROUND_LLM_POLISH", "") or "").strip().lower()
    if not raw:
        raw = str(os.environ.get("KB_REFS_CARD_POLISH_USE_LLM", "1") or "").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def _generation_refs_precompute_enabled() -> bool:
    raw = str(os.environ.get("KB_GENERATION_PRECOMPUTE_REFS", "0") or "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def _generation_llm_retry_timeout_s() -> float:
    raw = str(os.environ.get("KB_GENERATION_LLM_RETRY_TIMEOUT_S", "8") or "8").strip()
    try:
        timeout_s = float(raw)
    except Exception:
        timeout_s = 8.0
    return max(4.0, min(12.0, timeout_s))


def provider_diagnostic(error: object, zh: bool) -> str:
    text = str(error)
    if re.search(r"quota|balance|insufficient|额度|余额", text, re.I):
        return "模型额度不足。" if zh else "Model quota exhausted."
    if re.search(r"429|rate.limit|请求过多", text, re.I):
        return "模型请求被限流。" if zh else "Model rate limit reached."
    if re.search(r"timed?\s*out|timeout|超时|408|504", text, re.I):
        return "模型响应超时。" if zh else "Model request timed out."
    if re.search(r"connection|network|offline|dns|断网|网络", text, re.I):
        return "模型网络连接失败。" if zh else "Model network connection failed."
    return ""
