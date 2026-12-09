from __future__ import annotations

from contextvars import ContextVar
from functools import wraps


_render_values: ContextVar[dict | None] = ContextVar('render_computation_values', default=None)
_MAX_VALUES = 2048


def with_render_computation_cache(function):
    """Share text-only calculations during one synchronous message render."""
    @wraps(function)
    def render(*args, **kwargs):
        if _render_values.get() is not None:
            return function(*args, **kwargs)
        token = _render_values.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _render_values.reset(token)
    return render


def memoize_render_computation(function=None, *, key=None):
    """Memoize pure text scores, never source verification or mutable results.

    Entries die with the render, and exact full inputs remain in the key.
    Outside that scope the original function runs normally.
    """
    def decorate(compute):
        @wraps(compute)
        def cached(*args, **kwargs):
            values = _render_values.get()
            if values is None:
                return compute(*args, **kwargs)
            inputs = key(*args, **kwargs) if key else (args, tuple(kwargs.items()))
            cache_key = (compute, inputs)
            try:
                hash(cache_key)
            except TypeError:
                return compute(*args, **kwargs)
            if cache_key in values:
                return values[cache_key]
            result = compute(*args, **kwargs)
            if len(values) < _MAX_VALUES:
                values[cache_key] = result
            return result
        return cached
    return decorate(function) if function is not None else decorate


def quote_binding_inputs(needle: str, block: dict | None):
    """Snapshot exactly the text/kind/heading read by quote binding scores."""
    if not isinstance(block, dict):
        return (needle, None)
    return (needle, str(block.get('raw_text') or block.get('text') or ''),
            str(block.get('kind') or ''), str(block.get('heading_path') or ''))
