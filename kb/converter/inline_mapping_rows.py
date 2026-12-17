"""Read inline mappings from Computer Modern glyphs and their physical baselines."""
from __future__ import annotations

from collections import defaultdict
import re

from kb.pdf_page_access import PAGE_GEOMETRY_LOCK

_SYMBOLS = {
    "→": r"\to", "∈": r"\in", "∇": r"\nabla", "×": r"\times", "ν": r"\nu", "†": r"\dagger",
    "σ": r"\sigma", "∞": r"\infty", "·": r"\cdot", "−": "-",
}
_FACE = re.compile(r"(?:CMMI|CMR|CMSY|MSBM)\d{1,2}")


def _maps(page, faces: set[str]) -> set[tuple]:
    """The zero-width '7' is only a CID. Require the embedded mapsto and arrowright pair."""
    import fitz

    refs, points = defaultdict(set), defaultdict(list)
    with PAGE_GEOMETRY_LOCK:
        for xref, ext, kind, name, *_ in page.get_fonts():
            face = re.sub(r"^[A-Z]{6}\+", "", name)
            if face in faces:
                refs[face].add((xref, ext, kind))
        for span in page.get_texttrace():
            if span["font"] in refs:
                for _, gid, origin, _ in span["chars"]:
                    points[span["font"], origin].append(gid)
    matches = set()
    for face, entries in refs.items():
        if len(entries) != 1 or not re.fullmatch(r"CMSY\d{1,2}", face):
            continue
        xref, ext, kind = next(iter(entries))
        if xref <= 0 or (ext, kind) != ("pfa", "Type1"):
            continue
        with PAGE_GEOMETRY_LOCK:
            raw = page.parent.extract_font(xref)[3]
        if not raw or len(raw) > 2**20:
            continue
        font = fitz.Font(fontbuffer=raw)
        for key, pair in points.items():
            if key[0] == face and len(pair) == 2 and 0 < min(pair) <= max(pair) < font.glyph_count:
                names = [fitz.mupdf.fz_get_glyph_name2(font.this, gid) for gid in pair]
                if names == ["mapsto", "arrowright"]:
                    matches.add(key)
    return matches


def _chars(span, confirmed):
    items = span["chars"]
    for i, c in enumerate(items):
        text = c["c"]
        if (span["font"], c["origin"]) in confirmed:
            if (text == "7" and c["bbox"][0] == c["bbox"][2] and i + 1 < len(items)
                    and items[i+1]["c"] == "→" and c["origin"] == items[i+1]["origin"]):
                continue
            if text != "→" or not i or items[i-1]["c"] != "7" or items[i-1]["origin"] != c["origin"]:
                raise ValueError("Incomplete mapsto pair")
            text = r"\mapsto"
        elif text == "7" and span["font"].startswith("CMSY"):
            raise ValueError("Unverified overlay")
        elif span["font"].startswith("MSBM") and re.fullmatch("[A-Z]", text):
            text = r"\mathbb{" + text + "}"
        elif span["font"].startswith("CMSY") and re.fullmatch("[A-Z]", text):
            text = r"\mathcal{" + text + "}"
        elif text in _SYMBOLS:
            text = _SYMBOLS[text]
        elif not text.isspace() and not re.fullmatch(r"[a-zA-Z0-9|()[\].,=+:;<>-]", text):
            raise ValueError("Unknown symbol")
        if not text.isspace():
            yield text, c


def _levels(spans, y, size, confirmed):
    """Validate a printed row in reading order. Preserve a second script on the first."""
    end = x = prev_y = prev_size = None
    group = ""
    for span in spans:
        for text, char in _chars(span, confirmed):
            left, base = char["origin"]
            ratio = span["size"] / size
            delta = (base - y) / size
            if .91 <= ratio <= 1.01 and abs(delta) <= .08:
                level = ""
            elif .59 < ratio < .84 and .12 < abs(delta) < .6 and x is not None:
                level = "^" if delta < 0 else "_"
            elif (.4 < ratio < .58 and group and prev_size and ratio < .85 * prev_size
                  and .08 < abs(delta - prev_y) < .44):
                level = group[0] + ("^" if delta < prev_y else "_")
            else:
                raise ValueError("Uncertain script level")
            if group == "^" and level == "_":
                if abs(left - x) > .2 * size:
                    raise ValueError("Unaligned upper and lower runs")
            elif end is not None and not -.13 * size <= left - end < size:
                raise ValueError("Overlapping glyphs or separated columns")
            if not group or level != group:
                x = left
            end, prev_y, prev_size, group = char["bbox"][2], delta, ratio, level
            yield level, text, char


def _inline(spans, y, size, confirmed) -> list[dict]:
    result = []
    command = False
    group = ""
    for level, text, c in _levels(spans, y, size, confirmed):
        prefix = ""
        if level != group:
            common = int(bool(group and level and group[0] == level[0]))
            prefix = "}" * (len(group) - common) + "".join(k + "{" for k in level[common:])
        if command and not prefix and text.isascii() and text.isalpha():
            prefix = " "
        command = bool(re.fullmatch(r"\\[a-zA-Z]+", text))
        for letter in prefix + text:
            result.append({"c": letter, "bbox": c["bbox"]})
        group = level
    if not result:
        return []
    result.extend(dict(result[-1], c="}") for _ in group)
    leading = spans[0]["chars"][0]
    gap = [leading] if leading["c"].isspace() else []
    return [*gap, dict(result[0], c="$"), *result, dict(result[-1], c="$")]


def _row(lines, y, size, confirmed):
    import fitz

    area = fitz.Rect()
    chars, terms = [], []
    for line in lines:
        area |= fitz.Rect(line["bbox"])
        for span in line["spans"]:
            if _FACE.fullmatch(span["font"]) or span["size"] < .85 * size:
                terms.append(span)
                continue
            if terms:
                chars.extend(_inline(terms, y, size, confirmed))
                terms.clear()
            chars.extend(span["chars"])
    if terms:
        chars.extend(_inline(terms, y, size, confirmed))
    text = "".join(c["c"] for c in chars)
    if not text.strip() or re.search(r"[\x00-\x1f\ufffd]", text):
        raise ValueError("Incomplete row")
    return dict(lines[0], bbox=tuple(area), verified_prose=True, printed_comparison=text.strip(), spans=[
        dict(lines[0]["spans"][0], bbox=tuple(area), size=size, text=text, chars=chars)
    ])


def _group_rows(lines):
    size = max(s["size"] for line in lines for s in line["spans"])
    if not 6 <= size <= 16:
        raise ValueError("Not body text")
    rows = []
    for line in lines:
        if tuple(line["dir"]) != (1, 0):
            raise ValueError("Not horizontal")
        ys = [c["origin"][1] for s in line["spans"] if s["size"] >= .91 * size
              for c in s["chars"] if c["c"].strip()]
        if not ys or max(ys) - min(ys) > .08 * size:
            raise ValueError("Unclear baseline")
        y = ys[0]
        if not rows or abs(rows[-1][1] - y) > .08 * size:
            if rows and not .8 * size <= y - rows[-1][1] <= 1.8 * size:
                raise ValueError("Non-contiguous rows")
            rows.append(([], y, size))
        rows[-1][0].append(line)
    return rows


def mapping_rows(page, blocks, source):
    """Only replace complete local prose blocks with demonstrable mapping symbols."""
    candidates, faces = [], set()
    for block in blocks:
        lines = block.get("lines") or ()
        if not 1 <= len(lines) <= 48:
            continue
        text = "".join(map(source, lines))
        if ("7→" not in text or len(text) > 3000 or re.search(r"[$\\_^{}]", text)
                or len(re.findall(r"[a-zA-Z]{3,}", text)) < 4):
            continue
        candidates.append(lines)
        faces.update(s["font"] for line in lines for s in line["spans"] if s["font"].startswith("CMSY"))
    if not candidates or not (confirmed := _maps(page, faces)):
        return
    for lines in candidates:
        try:
            groups = _group_rows(lines)
            stop = max(i for i, (rows, _, _) in enumerate(groups, 1) if any("7→" in source(l) for l in rows))
            # Complete an unfinished mapping statement through the next
            # physical line. Leave later, independent sentences untouched.
            tail = "".join(source(l) for l in groups[stop-1][0]).rsplit("7→", 1)[-1]
            if stop < len(groups) and not re.search(r"[.?!](?:\s|$)", tail):
                stop += 1
            changes = [(rows, _row(rows, y, size, confirmed)) for rows, y, size in groups[:stop]]
            mapped = [source(row) for _, row in changes]
            if sum(t.count(r"\mapsto") for t in mapped) == sum(source(l).count("7→") for l in lines):
                yield from changes
        except (KeyError, TypeError, ValueError):
            continue
