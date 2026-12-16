"""Prove inline TeX against the actual printed font runs, at the matched offset."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .converter.printed_caption_flow import _script, _symbol


_BASE = re.compile(r"(?<![a-zA-Z])(?:[kMG]?pc|[kcm]?m|[kMG]?Hz|[kMG]?yr|[a-zA-Zα-ωΑ-Ω])$")
_TOKEN = re.compile(r"\$([^$\n]{1,120})\$")


@dataclass
class Projection:
    text: str
    required: dict[int, str]
    internal: set[int]


class PrintedRuns:
    """Map a supported TeX spelling to complete baselines and a physical string.

    A span that starts with a synthesized space can inherit the origin of
    the preceding span. Use the last real glyph of the base instead.
    """

    def __init__(self, page, quote: str):
        self.tokens: dict[int, str] = {}
        self.unit_gaps: set[int] = set()
        self.spellings: dict[str, set[str]] = {}
        self.operators: set[tuple] = set()
        if r"\sum" in quote:
            from .converter.pdf_delimiters import _named_glyphs

            try:
                self.operators = {point for _, point, name in _named_glyphs(page, {"P"})
                                  if name == "summationtext"}
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OSError):
                pass

    def _add(self, at: int, tex: str, physical: str) -> None:
        self.tokens[at] = tex
        self.spellings.setdefault(tex, set()).add(physical)

    def record(self, spans, values, start, following):
        from .converter.pdf_delimiters import _key

        if not spans:
            return
        raw = [{**s, "text": v} for s, v in zip(spans, values)]
        # Stacked limits can occupy two consecutive PDF lines. Only
        # _script's size, common x and opposite displacement can join them.
        if (following and len(following) == 1 and len(raw) > 1 and raw[-1].get("origin")
                and following[0].get("origin") and raw[-1].get("size") and following[0].get("size")
                and abs(raw[-1]["origin"][0] - following[0]["origin"][0]) < .5
                and abs(raw[-1]["size"] - following[0]["size"]) < .1):
            tail = following[0]
            raw.append({**tail, "text": "".join(c["c"] for c in tail["chars"])})
        if any(not part.get("origin") or not part.get("size") or not part.get("bbox") for part in raw):
            return
        pos = start
        for i, value in enumerate(values):
            pos += len(value)
            s = raw[i]
            if not value or not s.get("chars"):
                continue
            c = s["chars"][-1]
            if not c.get("origin"):
                continue
            if (value.endswith(("<", ">")) and i + 1 < len(values)
                    and values[i + 1] == "∼" and raw[i+1].get("chars")):
                from .converter.inline_math_prose import stacked_comparison

                if op := stacked_comparison(c, raw[i+1]["chars"][0]):
                    self._add(pos - 1, op, value[-1] + "∼")
                    continue
            if self.operators and value.endswith("P") and _key(s.get("font"), c["origin"]) in self.operators:
                self._add(pos - 1, r"\sum", "P")
                continue
            if i + 1 >= len(values) or not (m := _BASE.search(value)):
                continue
            proof = _script(raw, i + 1, s["size"], c["origin"][1])
            if not proof:
                continue
            script, end = proof
            base = m.group()
            if len(base) > 1 and not re.fullmatch(r"\^\{[+-]?\d{1,2}\}", script):
                continue
            if len(base) > 1 and m.start() and value[m.start() - 1].isdigit():
                self.unit_gaps.add(pos - len(base))
            physical = base + "".join(r["text"] for r in raw[i + 1:end])
            self._add(pos - len(base), _symbol(base) + script, physical)

    def project(self, quote: str) -> Projection | None:
        """Resolve complete tokens, including units or adjacent variables inside one pair of dollars."""
        if not self.tokens or "$" not in quote:
            return None
        parts = []
        required = {}
        internal = set()
        offset = start = 0
        for match in _TOKEN.finditer(quote):
            before = quote[start:match.start()]
            if "$" in before:
                return None
            parts.append(before)
            offset += len(before)
            token = match[1]
            while token:
                # Never accept the shorter spelling of a stacked variable.
                key = max((t for t in self.spellings if token.startswith(t)), key=len, default="")
                if not key or len(self.spellings[key]) != 1:
                    return None
                physical, = self.spellings[key]
                parts.append(physical)
                required[offset] = key
                internal.update(range(offset + 1, offset + len(physical)))
                offset += len(physical)
                token = token[len(key):]
            start = match.end()
        if not required or "$" in quote[start:]:
            return None
        return Projection("".join(parts) + quote[start:], required, internal)
