"""Independently transcribe the supported inline notation of the PDF fixtures.

Positions here are character offsets in the visible spelling. No converter,
retrieval or production glyph locator is used to supply the expected text.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


_MATH = re.compile(r"\$([^$\n]{1,140})\$")
_ATOM = re.compile(
    r"(\\Omega|\\theta|\\mu|\\alpha|\\beta|[GMk]?pc|[kMG]?Hz|[kcm]?m|[A-Za-z]|\d{1,6})"
    r"(?:\^\{([a-zA-Z]{1,5}|[+-]?\d{1,3})\})?"
    r"(?:_\{(\\nu|[A-Za-z0-9]{1,8}(?:,[A-Za-z0-9]{1,4}(?:\.\d{1,5})?)?)\})?"
)
_SYMBOLS = {r"\Omega": "Ω", r"\theta": "θ", r"\mu": "μ", r"\alpha": "α", r"\beta": "β", r"\nu": "ν"}


@dataclass(frozen=True)
class Script:
    at: int
    base: str
    upper: str
    lower: str


def project(quote: str) -> tuple[str, list[Script], list[int]]:
    scripts, sums = [], []
    result = ""
    pos = 0
    for token in _MATH.finditer(quote):
        result += quote[pos:token.start()]
        pos = token.end()
        if token[1] in {r"\gtrsim", r"\lesssim"}:
            result += ">∼" if token[1] == r"\gtrsim" else "<∼"
            continue
        if token[1] == r"\sum":
            # The test font maps its summation operator to P. Verify the
            # physical glyph independently before counting this character.
            sums.append(len(result))
            result += "P"
            continue
        atoms = []
        text, i = "", 0
        while i < len(token[1]):
            part = _ATOM.match(token[1], i)
            if not part or not (part[2] or part[3]):
                result += token[0]
                break
            base, upper, lower = (_SYMBOLS.get(v, v) for v in part.groups(""))
            atoms.append(Script(len(result) + len(text), base, upper, lower))
            text += base + upper + lower
            i = part.end()
        else:
            result += text
            scripts.extend(atoms)
    return result + quote[pos:], scripts, sums


def summation_origins(page) -> set[tuple[str, tuple[float, float]]]:
    """Require the embedded Type 1 glyph at the actual origin, independently of the PDF code."""
    import fitz

    refs = {}
    for ref, ext, kind, name, *_ in page.get_fonts():
        if ext == "pfa" and kind == "Type1":
            refs.setdefault(name.split("+")[-1], set()).add(ref)
    fonts = {}
    operators = set()
    for s in page.get_texttrace():
        ids = refs.get(s["font"])
        if not ids or len(ids) != 1:
            continue
        unknown = [(gid, pt) for value, gid, pt, _ in s["chars"] if value == 65533 and gid > 0]
        if not unknown:
            continue
        if s["font"] not in fonts:
            payload = page.parent.extract_font(next(iter(ids)))[3]
            if not payload or len(payload) > 1048576:
                continue
            fonts[s["font"]] = fitz.Font(fontbuffer=payload)
        font = fonts[s["font"]]
        for gid, pt in unknown:
            if gid < font.glyph_count and fitz.mupdf.fz_get_glyph_name2(font.this, gid) == "summationtext":
                operators.add((s["font"], pt))
    return operators
