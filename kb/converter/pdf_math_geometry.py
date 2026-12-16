from __future__ import annotations

import re

import fitz

from kb.pdf_page_access import get_pdf_text

from .pdf_script_runs import signed_exponent_end

_MathSpan = tuple[float, float, float, float, float, str, dict]


def styled_span_text(span: dict, *, inline: bool = False) -> str:
    """Preserve known TeX symbol alphabets; ordinary italic letters stay ordinary."""
    text = str(span.get("text") or "")
    if not text:
        text = "".join(str(ch.get("c") or "") for ch in span.get("chars", []))
    font = re.sub(r"^[A-Z]{6}\+", "", str(span.get("font") or ""))
    alphabet = "mathcal" if re.fullmatch(r"CMSY\d+", font) else ""
    if not alphabet:
        return text
    def replace(match):
        value = "\\" + alphabet + "{" + match.group() + "}"
        return "$" + value + "$" if inline else value
    return re.sub(r"[A-Z]", replace, text)


def coalesce_baseline_lines(lines: list[dict]) -> list[dict]:
    """Join adjacent fragments of one physical line within a raw PDF block."""
    result: list[dict] = []
    for line in lines:
        spans = line.get("spans") or []
        origins = [s["origin"][1] for s in spans if s.get("origin") and s.get("text", "").strip()]
        if result and origins and not (line.get("verified_prose") or result[-1].get("verified_prose")):
            prev = result[-1]
            previous = [s["origin"][1] for s in prev.get("spans", [])
                        if s.get("origin") and s.get("text", "").strip()]
            size = max((float(s.get("size") or 0) for s in spans), default=0)
            a, b = fitz.Rect(prev["bbox"]), fitz.Rect(line["bbox"])
            if (previous and size > 0 and max(origins + previous) - min(origins + previous) <= size * .12
                    and 0 <= b.x0 - a.x1 <= size * 3):
                result[-1] = {**prev, "bbox": tuple(a | b), "spans": prev["spans"] + spans}
                continue
        result.append(line)
    return result


def _linear_script_math(spans: list[dict]) -> str:
    """Decode a single baseline and its smaller scripts; reject multiline layouts.

    Origins, rather than font bounding-box centers, distinguish scripts across
    fonts with different ascenders. Recursion retains a complement on a subscript.
    Fractions and multiple display rows keep the existing conservative fallback.
    """
    if not spans or any(not sp.get("origin") for sp in spans):
        return ""
    size = max(float(sp.get("size") or 0) for sp in spans)
    if size <= 0:
        return ""
    bases = [sp for sp in spans if float(sp.get("size") or 0) >= size * .9]
    baseline = sum(sp["origin"][1] for sp in bases) / len(bases)
    if max(abs(sp["origin"][1] - baseline) for sp in bases) > size * .15:
        return ""
    bases.sort(key=lambda sp: sp["bbox"][0])
    scripts = [sp for sp in spans if sp not in bases]
    if not scripts:
        return ""
    if any(re.search(r"[A-Za-z]{3,}", str(sp.get("text") or "")) for sp in spans):
        return ""  # Preserve prose spacing and tail detection in the existing fallback.
    attached: dict[int, dict[str, list[dict]]] = {}
    for sp in sorted(scripts, key=lambda sp: (-float(sp.get("size") or 0), sp["bbox"][0])):
        # A smaller glyph may itself carry a superscript (e.g. J^c in x_{J^c}).
        parents = [candidate for candidate in scripts if candidate is not sp
                   and float(candidate.get("size") or 0) >= float(sp.get("size") or 0) / .88
                   and candidate["bbox"][0] <= sp["bbox"][0]
                   and -size * .2 <= sp["bbox"][0] - candidate["bbox"][2] <= size * .5]
        if parents:
            parent = max(parents, key=lambda candidate: candidate["bbox"][0])
        else:
            candidates = [candidate for candidate in bases if candidate["bbox"][0] <= sp["bbox"][0]]
            if not candidates:
                return ""
            parent = candidates[-1]
        if parent.get("text") == "ˆ" and (sp.get("text") or "").startswith(("−", "-", "+")):
            # Defer signed powers to the overprint check. A lower index on
            # a marked variable must not discard every other script in the row.
            return ""
        delta = sp["origin"][1] - parent["origin"][1]
        if sp["bbox"][0] - parent["bbox"][2] > size * .7 or abs(delta) > size:
            return ""
        if abs(delta) < float(parent.get("size") or size) * .08:
            return ""  # Small text on the baseline is not necessarily a script.
        kind = "^" if delta < 0 else "_"
        attached.setdefault(id(parent), {}).setdefault(kind, []).append(sp)

    def render(sp):
        value = styled_span_text(sp).strip().replace("∗", r"\ast")
        for kind in ("^", "_"):
            group = attached.get(id(sp), {}).get(kind, [])
            if group:
                value += kind + "{" + "".join(render(item) for item in sorted(group, key=lambda item: item["bbox"][0])) + "}"
        return value
    return "".join(render(sp) for sp in bases)


def _math_spans(payload: dict) -> list[tuple[fitz.Rect, dict]]:
    result = []
    for block in payload.get("blocks") or []:
        for line in block.get("lines") or []:
            for span in line.get("spans") or []:
                text = str(span.get("text") or "")
                if not text.strip():
                    # Some PDFs store glyphs only in chars. Discard the character
                    # records and image payloads once the span text is available.
                    try:
                        text = "".join(str(ch.get("c") or "") for ch in span.get("chars") or [])
                    except (AttributeError, TypeError):
                        continue
                if not text.strip() or not span.get("bbox"):
                    continue
                try:
                    rect = fitz.Rect(tuple(float(x) for x in span["bbox"]))
                except (TypeError, ValueError, OverflowError, AssertionError):
                    continue
                result.append((rect, {"text": text, "size": span.get("size"), "font": span.get("font"),
                                      "bbox": span["bbox"], "origin": span.get("origin")}))
    return result


class PageMathReader:
    """Lazy, render-local span geometry. Never share page objects or data across renders."""

    def __init__(self, page):
        self._page = page
        self._spans: list[tuple[fitz.Rect, dict]] | None = None

    def read(self, bbox: tuple[float, float, float, float]) -> str:
        try:
            clip = fitz.Rect(bbox)
            if clip.width <= 2 or clip.height <= 2:
                return ""
            if self._spans is None:
                try:
                    raw = get_pdf_text(self._page, "rawdict")
                except Exception:
                    # Do not cache a transient fallback or a failed read.
                    return _math_in_clip(_math_spans(get_pdf_text(self._page, "dict")), clip)
                self._spans = _math_spans(raw)
            return _math_in_clip(self._spans, clip)
        except Exception:
            return ""


def extract_math_raw(page, bbox: tuple[float, float, float, float]) -> str:
    """Read a single clip, preserving the original one-shot entry point."""
    return PageMathReader(page).read(bbox)


def _accented_powers(line: list[_MathSpan]) -> list[_MathSpan]:
    """An overprinted hat is part of its base, never itself the base of a power."""
    if not any(run[5] == "ˆ" for run in line):
        return line
    result: list[_MathSpan] = []
    for i, mark in enumerate(line):
        if result and mark[5] == "ˆ" and i + 1 < len(line) and line[i + 1][5] in {"−", "-", "+"}:
            x0, y0, x1, y1, size, text, base = result[-1]
            # Require a single variable covered by the mark.
            # Use the variable's original baseline.
            center = (mark[0] + mark[2]) / 2
            if (size > 0 and base.get("origin") and mark[6].get("origin")
                    and re.fullmatch(r"[A-Za-z]", base["text"])
                    and .95 <= mark[4] / size <= 1.05
                    and .15 <= (base["origin"][1] - mark[6]["origin"][1]) / size <= .45
                    and .25 * size <= mark[2] - mark[0] <= .8 * size
                    and x0 + .15 * size <= center <= x1 - .1 * size and mark[2] <= x1 + .1 * size):
                bounds = (x0, y0, max(x1, mark[2]), y1)
                combined = dict(base, bbox=bounds)
                if signed_exponent_end([combined, *(s[6] for s in line[i + 1:i + 11])], 1):
                    result[-1] = (*bounds, size, r"\hat{" + text + "}", combined)
                    continue
        result.append(mark)
    return result


def _math_in_clip(geometry: list[tuple[fitz.Rect, dict]], clip: fitz.Rect) -> str:
    spans: list[_MathSpan] = []
    selected: list[dict] = []
    for r, source in geometry:
        if r.x1 <= clip.x0 or r.x0 >= clip.x1 or r.y1 <= clip.y0 or r.y0 >= clip.y1:
            continue
        # A tall glyph in a neighbouring line may overlap by a sliver.
        intersection = r & clip
        if not r.intersects(clip) or intersection.width * intersection.height < r.width * r.height * .6:
            continue
        selected.append(source)
        size = float(source.get("size") or 0)
        spans.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1), size, styled_span_text(source), source))

    if not spans:
        return ""

    linear = _linear_script_math(selected)
    if linear:
        return linear

    # Sort top-to-bottom, left-to-right
    spans.sort(key=lambda x: (x[1], x[0]))

    # Group spans into lines by y proximity
    lines: list[list[_MathSpan]] = []
    cur: list[_MathSpan] = []
    cur_y = None
    for sp in spans:
        y0, y1, size = sp[1], sp[3], sp[4]
        cy = (y0 + y1) / 2.0
        if cur_y is None:
            cur_y = cy
            cur = [sp]
            continue
        tol = max(2.0, (size or 10.0) * 0.65)
        if abs(cy - cur_y) <= tol:
            cur.append(sp)
            # update running center y
            cur_y = (cur_y * 0.7) + (cy * 0.3)
        else:
            lines.append(cur)
            cur = [sp]
            cur_y = cy
    if cur:
        lines.append(cur)

    def _median(xs: list[float]) -> float:
        if not xs:
            return 0.0
        xs2 = sorted(xs)
        mid = len(xs2) // 2
        return xs2[mid] if (len(xs2) % 2 == 1) else (xs2[mid - 1] + xs2[mid]) / 2.0

    out_lines: list[str] = []
    for ln in lines:
        ln.sort(key=lambda x: x[0])
        ln = _accented_powers(ln)
        centers = [((x[1] + x[3]) / 2.0) for x in ln]
        sizes = [float(x[4] or 0.0) for x in ln]
        base_c = _median(centers)
        base_s = _median([s for s in sizes if s > 0.0]) or 0.0
        # Estimate line height
        heights = [max(1.0, float(x[3] - x[1])) for x in ln]
        lh = _median(heights) or 10.0

        parts: list[str] = []
        prev_x1 = None
        # Keep the original line statistics. Join fonts only when both
        # the fallback classifier and the actual origins say superscript.
        runs = [item[6] for item in ln]
        consumed = 0
        for i, (x0, y0, x1, y1, size, txt, _) in enumerate(ln):
            if i < consumed:
                continue
            t = str(txt)
            # Normalize some common math glyphs early
            t = (
                t.replace("\u2299", r"\odot")
                .replace("\u2208", r"\in")
                .replace("\u00d7", r"\times")
                .replace("\u00b7", r"\cdot")
            )
            t = re.sub(r"\s+", " ", t).strip()
            if not t:
                continue
            c = (y0 + y1) / 2.0
            is_small = (base_s > 0.0) and (size > 0.0) and (size <= base_s * 0.88)
            # Sup/sub classification by relative center y
            super_th = base_c - (lh * 0.22)
            sub_th = base_c + (lh * 0.22)
            if is_small and c < super_th:
                end = signed_exponent_end(runs, i)
                if (end and sizes[i - 1] >= .9 * base_s
                        and all(centers[j] < super_th and sizes[j] <= .88 * base_s for j in range(i + 1, end))):
                    t += "".join(item[5] for item in ln[i + 1:end])
                    x1, consumed = ln[end - 1][2], end
                t = "^{" + t + "}"
            elif is_small and c > sub_th:
                t = "_{" + t + "}"

            # Insert a space if there is a large horizontal gap between spans
            if prev_x1 is not None:
                gap = float(x0) - float(prev_x1)
                if gap > max(2.0, (base_s or 10.0) * 0.4):
                    parts.append(" ")
            parts.append(t)
            prev_x1 = x1

        line_s = "".join(parts).strip()
        if line_s:
            out_lines.append(line_s)

    return "\n".join(out_lines).strip()


_INTERVAL_LABEL = re.compile(
    r"\(\s*\d{1,3}(?:\.\d+)?\s*%[^()\n]{0,140}\)[.,;]?\s*\(\s*\d{1,4}[a-z]?\s*\)"
)


def order_measurement_labels(blocks: list, pairs: set[tuple[int, int]]) -> list:
    """Keep a printed interval and equation number to the right of their measurement.

    A wrapped label may begin above its formula. Only undo that adjacent
    inversion when both originated in the same PDF block, in formula-first order.
    """
    if not pairs:
        return blocks
    ordered = list(blocks)
    for i in range(1, len(ordered)):
        label, formula = ordered[i - 1:i + 1]
        if (id(formula), id(label)) not in pairs:
            continue
        if (any(b.is_caption or b.is_table or b.is_code or b.heading_level for b in (formula, label))
                or not _INTERVAL_LABEL.fullmatch(label.text.strip())
                or not re.search(r"=\s*[+−-]?\s*\d", formula.text)):
            continue
        left, right = fitz.Rect(formula.bbox), fitz.Rect(label.bbox)
        size = float(formula.max_font_size)
        if (size > 0 and 0 < right.x0 - left.x1 <= 2 * size
                and right.y0 <= left.y0 and abs((left.y0 + left.y1) - (right.y0 + right.y1)) <= size
                and 0 < max(left.height, right.height) <= 3 * size):
            ordered[i - 1], ordered[i] = formula, label
    return ordered
