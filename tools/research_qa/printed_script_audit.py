"""Independently transcribe the supported inline notation of the PDF fixtures.

Positions here are character offsets in the visible spelling. No converter,
retrieval or production glyph locator is used to supply the expected text.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


_MATH = re.compile(r"\$([^$\n]{1,140})\$")
_ATOM = re.compile(
    r"(\\(?:Omega|theta|mu|alpha|beta|omega|sigma|tau)|[GMk]?pc|[kMG]?Hz|[kcm]?m|[A-Za-z)]|[+-]?\d{1,6}(?:\.\d+)?)"
    r"(?:\^\{([a-zA-Z]{1,5}|[+-]?(?:\(\d+\.\d+\))?\d{1,3}(?:\.\d+)?(?:\\tau)?)\})?"
    r"(?:_\{(\\(?:nu|Lambda|ast)|[+-]?(?:\(\d+\.\d+\))?\d+\.\d+"
    r"|[A-Za-z0-9]{1,8}(?:,[A-Za-z0-9]{1,4}(?:\.\d{1,5})?)?)\})?"
)
_SYMBOLS = {r"\Omega": "Ω", r"\theta": "θ", r"\mu": "μ", r"\alpha": "α", r"\beta": "β", r"\nu": "ν",
            r"\sigma": "σ", r"\omega": "ω", r"\tau": "τ", r"\Lambda": "Λ", r"\ast": "∗"}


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
            # P is only a comparison placeholder. Verify the actual embedded
            # glyph at that origin for both text and display operators.
            sums.append(len(result))
            result += "P"
            continue
        atoms = []
        wrapped = token[1].startswith("(") and ")^{" in token[1]
        text, i = ("(", 1) if wrapped else ("", 0)
        while i < len(token[1]):
            part = _ATOM.match(token[1], i)
            if not part or not (part[2] or part[3]) or (part[1] == ")" and not wrapped):
                result += token[0]
                break
            base, upper, lower = (_SYMBOLS.get(v, v) for v in part.groups(""))
            upper = upper.replace(r"\tau", "τ")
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
            if gid < font.glyph_count and fitz.mupdf.fz_get_glyph_name2(font.this, gid) in {
                "summationtext", "summationdisplay",
            }:
                operators.add((s["font"], pt))
    return operators


def _operator(page, char: dict) -> str:
    """Read a suspected equality or slash directly from the glyph at 864 dpi."""
    import fitz
    import numpy as np

    c = char["c"]
    rect = fitz.Rect(char["bbox"])
    if not page.rect.contains(rect) or not (2 < rect.width < 20 and 3 < rect.height < 22):
        return c
    pix = page.get_pixmap(clip=rect, matrix=fitz.Matrix(12, 12), colorspace=fitz.csGRAY, annots=False)
    mask = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 128
    y, x = np.where(mask)
    if not len(x) or x.min() <= 0 or x.max() >= pix.width - 1:
        return c
    filled = np.unique(y)
    runs = np.split(filled, np.flatnonzero(np.diff(filled) > 1) + 1)
    if c == "¼" and len(runs) == 2:
        top, bottom = runs
        # Each rail must cover the same broad interval. Reject text that
        # happens to have nonzero pixels on just two groups of scanlines.
        gap = bottom[0] - top[-1]
        if (.08 * pix.height < gap < .26 * pix.height and abs(len(top) - len(bottom)) <= 2
                and all(1 < len(r) < .1 * pix.height for r in runs)
                and np.all(mask[filled, int(.18 * pix.width):int(.82 * pix.width)])):
            return "="
    if (c == "=" and len(runs) == 1 and len(filled) > .75 * pix.height
            and np.ptp(x) > .55 * pix.width and mask.sum(axis=1).max() < .24 * pix.width
            and np.corrcoef(x, y)[0, 1] < -.95):
        return "/"
    return c


def printed_operators(page, row: dict) -> dict:
    """Project only independently verified glyphs, preserving original coordinates."""
    if page.rotation or not any(c["c"] == "¼" for s in row["spans"] for c in s["chars"]):
        return row

    def checked(char):
        if char["c"] in {"=", "¼"} and (c := _operator(page, char)) != char["c"]:
            return dict(char, c=c, checked_operator=True)
        return char

    return dict(row, spans=[dict(s, chars=[checked(c) for c in s["chars"]]) for s in row["spans"]])
