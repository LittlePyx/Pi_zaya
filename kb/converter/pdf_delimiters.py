"""Restore a printed delimiter only when every instance of a raw code agrees on this page."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
import re

from kb.pdf_page_access import PAGE_GEOMETRY_LOCK

from .pdf_heading_evidence import FENCE, PAGE


CONTROL = re.compile(r"[\x00-\x08\x0e-\x1b]")
_NAME = re.compile(r"(paren|bracket|brace)(left|right)(?:big|Big)g?")
_PAIRS = {"paren": "()", "bracket": "[]", "brace": "{}"}
_SUBSET = re.compile(r"^[A-Z]{6}\+")


def _key(font: str, origin: tuple) -> tuple:
    return font, round(origin[0], 2), round(origin[1], 2)


def _display_outline(font, gid):
    """The text line descent can cut off the bottom of a large operator."""
    import fitz

    try:
        matrix = fitz.mupdf.FzMatrix()
        path = fitz.mupdf.fz_outline_glyph(font.this, gid, matrix)
        bounds = path.fz_bound_path(fitz.mupdf.FzStrokeState(None), matrix)
        if .6 < bounds.y1 - bounds.y0 < 2.5 and -2.5 <= bounds.y0 < 0 <= bounds.y1 < 1:
            return -bounds.y1, -bounds.y0
    except (AttributeError, RuntimeError, ValueError, TypeError):
        pass
    return None


def _named_glyphs(page, wanted: set[str], *, outlines=None) -> Iterator[tuple[str, tuple, str]]:
    """Join CID fallback text to the actual glyph index by font and origin.

    A code such as 0x02 alone does not mean "[". In particular, a CFF
    font in the same document can use the code for another symbol.
    """
    import fitz

    with PAGE_GEOMETRY_LOCK:
        data = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
        codes = [(c["c"], _key(span["font"], c["origin"]))
                 for block in data["blocks"] for line in block.get("lines", ())
                 for span in line["spans"] for c in span["chars"] if c["c"] in wanted]
        if not codes:
            return
        points = {point for _, point in codes}
        ids = defaultdict(list)
        for run in page.get_texttrace():
            for value, gid, origin, _ in run["chars"]:
                if (point := _key(run["font"], origin)) in points:
                    ids[point].append(gid if value == 0xfffd else -1)

    # Keep font objects local to this page, including failures and aliases.
    refs = defaultdict(set)
    for xref, extension, kind, name, *_ in page.get_fonts():
        refs[_SUBSET.sub("", name)].add((xref, extension, kind))
    fonts = {}
    for code, point in codes:
        face = point[0]
        if face not in fonts:
            fonts[face] = None
            if len(refs[face]) == 1 and re.fullmatch(r"CMEX\d{1,2}|txexs?", face):
                xref, extension, kind = next(iter(refs[face]))
                if xref > 0 and extension == "pfa" and kind == "Type1":
                    payload = page.parent.extract_font(xref)[3]
                    if payload and len(payload) <= 2**20:
                        fonts[face] = fitz.Font(fontbuffer=payload)
        font = fonts[face]
        name = ""
        if font and len(ids[point]) == 1 and 0 < ids[point][0] < font.glyph_count:
            name = fitz.mupdf.fz_get_glyph_name2(font.this, ids[point][0]) or ""
            if outlines is not None and name == "summationdisplay":
                if extent := _display_outline(font, ids[point][0]):
                    outlines[point] = extent
        yield code, point, name


def _glyphs(page, wanted: set[str]) -> Iterator[tuple[str, str]]:
    for code, _, name in _named_glyphs(page, wanted):
        match = _NAME.fullmatch(name)
        yield code, _PAIRS[match[1]][int(match[2] == "right")] if match else ""


def inline_sums(page, spans) -> set[tuple]:
    """Only the printed text-style operator, at its own origin in the embedded font."""
    wanted = {s["text"] for s in spans if len(s["text"]) == 1}
    return {point for code, point, name in _named_glyphs(page, wanted) if name == "summationtext"}


def _changes(page, counts: Counter) -> dict[str, str]:
    printed = defaultdict(list)
    for code, glyph in _glyphs(page, set(counts)):
        printed[code].append(glyph)
    # Preserve unknown codes one for one as their Unicode control pictures.
    # They remain identifiable and flagged for review, even in text editors
    # which treat NUL as the start of binary data.
    # The converter may have left printed glyphs inside a figure. All
    # printed occurrences must agree, and cover at least the emitted count.
    return {code: (values[0] if len(values) >= counts[code] and values[0] and len(set(values)) == 1 else chr(0x2400 + ord(code)))
            for code, values in printed.items()}


_MARKUP = re.compile(r"\][\[(:]|!\[|\[\s*\d+(?:[ ,\-–]*\d+)*\s*\]")


def _replace(line: str, changes: dict[str, str], *, display: bool) -> str:
    if (not CONTROL.search(line) or line.startswith(("    ", "\t")) or line.lstrip().startswith("|")
            or re.search(r"[\x60]|<[^\n>]+>|\]\(", line)):
        return line
    # Do not manufacture a link, image, citation or reference definition.
    candidate = "".join(changes.get(c, c) for c in line)
    if _MARKUP.findall(candidate) != _MARKUP.findall(line) and not (
        display and "[" not in candidate
    ):
        return line
    # A bare brace inside TeX would change grouping rather than display a glyph.
    return "".join(("\\" + changes[c]) if changes.get(c) in ("{", "}") else changes.get(c, c)
                   for c in line)


def restore_pdf_delimiters(text: str, document) -> str:
    """Act on physical pages with explicit markers, outside code and links."""
    if not CONTROL.search(text):
        return text
    lines = text.split("\n")
    pages = defaultdict(list)
    fence = ""
    page = 0
    for i, line in enumerate(lines):
        token = line.strip()
        if match := PAGE.fullmatch(token):
            if fence or int(match[1]) <= page:
                return text
            page = int(match[1])
        elif fence:
            if token.startswith(fence) and not token[len(fence):].strip(fence[0]).strip():
                fence = ""
        elif match := FENCE.match(token):
            fence = match[1]
        elif page and CONTROL.search(line):
            pages[page].append(i)
    for page, indices in pages.items():
        counts = Counter(c for i in indices for c in CONTROL.findall(lines[i]))
        try:
            changes = _changes(document[page - 1], counts)
        except Exception:
            # Native font errors do not all derive from RuntimeError.
            # Missing font APIs, malformed PDF or stale page. Report the
            # original control code via the analyzer rather than guessing.
            continue
        if changes:
            for i in indices:
                display = 0 < i < len(lines) - 1 and lines[i-1].strip() == lines[i+1].strip() == "$$"
                lines[i] = _replace(lines[i], changes, display=display)
    return "\n".join(lines)


UNREADABLE = re.compile(r"[\x00-\x08\x0e-\x1b\u2400-\u2408\u240e-\u241b]")


def glyph_diagnostics(text: str, source_pdf: Path | None) -> dict:
    """Keep a count and the physical pages for unresolved or ambiguous marks."""
    if not UNREADABLE.search(text):
        return {}
    fixed = text
    if source_pdf and CONTROL.search(text):
        try:
            import fitz

            with fitz.open(str(source_pdf)) as document:
                fixed = restore_pdf_delimiters(text, document)
        except Exception:
            # An unavailable source is counted as unresolved.
            pass
    remaining = len(UNREADABLE.findall(fixed))
    pages = set()
    if remaining:
        page = 0
        for line in fixed.split("\n"):
            if match := PAGE.fullmatch(line.strip()):
                page = int(match[1])
            elif page and UNREADABLE.search(line):
                pages.add(page)
    return {"source_verified_delimiters": len(UNREADABLE.findall(text)) - remaining,
            "unresolved_pdf_glyphs": remaining, "unresolved_pdf_glyph_pages": sorted(pages)}
