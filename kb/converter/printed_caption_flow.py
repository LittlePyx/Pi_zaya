"""Preserve printed inline notation when it breaks caption or sentence flow."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata

from .formula_markdown import GREEK_TO_LATEX
from .pdf_delimiters import _key, inline_sums
from .text_utils import LIGATURES


_LABEL = re.compile(r"^fig(?:\.|ure)\s*(\d{1,4})\s*[.:|]", re.I)
_TRANSLATE = str.maketrans(LIGATURES)


def _symbol(value: str) -> str:
    if value == "ℓ":
        return r"\ell"
    value = unicodedata.normalize("NFKC", value)
    return GREEK_TO_LATEX.get(value, r"\ast" if value == "∗" else value)


def _script(spans, pos, size, y, *, measurement=False):
    s = spans[pos]
    if not .60 <= s["size"] / size <= .82 or pos < 1:
        return None
    delta = (s["origin"][1] - y) / size
    sign = "_" if .11 <= delta <= .37 else "^" if -.55 <= delta <= -.18 else ""
    if not sign or abs((s["bbox"][0] - spans[pos - 1]["bbox"][2]) / size) > .16:
        return None

    def read(at):
        first = spans[at]
        j = at + 1
        while j < len(spans) and .60 <= spans[j]["size"] / size <= .82:
            if (abs(spans[j]["origin"][1] - first["origin"][1]) > .08
                    or abs(spans[j]["bbox"][0] - spans[j-1]["bbox"][2]) > .1 * size):
                break
            j += 1
        unit = "".join(t["text"] for t in spans[at:j]).translate(_TRANSLATE)
        unit = unit.replace("−", "-")
        if re.fullmatch(r"[a-zA-Z]{1,5}|[α-ωΑ-Ωµℓ∗]|(?:[a-zA-Z],)?[+-]?\d{1,4}(?:\.\d{1,4})?", unit):
            return _symbol(unit), j
        if measurement and re.fullmatch(r"[+-]\(\d{1,3}\.\d{1,8}\)\d{1,3}\.\d{1,8}", unit):
            return unit, j
        if re.fullmatch(r"[+-]?\d{1,2}[α-ω]", unit):
            return unit[:-1] + _symbol(unit[-1]), j
        return "", j

    unit, end = read(pos)
    if not unit:
        return None
    if end < len(spans) and spans[end]["size"] < .6 * size:
        nested = spans[end]
        if (sign != "_" or not .4 <= nested["size"] / size < .6
                or not .07 <= (nested["origin"][1] - s["origin"][1]) / size <= .22
                or abs(nested["bbox"][0] - spans[end-1]["bbox"][2]) > .1 * size
                or not re.fullmatch("[0-9]{1,2}", nested["text"])):
            return None
        unit += "_{" + nested["text"] + "}"
        end += 1
    tex = sign + "{" + unit + "}"
    if end < len(spans) and .60 <= spans[end]["size"] / size <= .82:
        # Simultaneous upper and lower limits share an origin, not a baseline.
        other = spans[end]
        # Italic correction can move the upper letters slightly right.
        # Require the lower index to start at the end of the same base.
        italic = (measurement and unit.isalpha() and other["text"].isalpha()
                  and abs(other["bbox"][0] - spans[pos-1]["bbox"][2]) <= .02 * size
                  and 0 < s["bbox"][0] - other["bbox"][0] <= .1 * size)
        if (sign != "^" or (not italic and abs(other["bbox"][0] - s["bbox"][0]) > .06 * size)
                or not .11 <= (other["origin"][1] - y) / size <= .42):
            return None
        lower, end = read(end)
        if not lower:
            return None
        tex += "_{" + lower + "}"
    return tex, end


def _line(spans, size, baseline, *, measurement=False):
    text = ""
    i = 0
    while i < len(spans):
        s = spans[i]
        value = s["text"]
        if not value or not .90 <= s["size"] / size <= 1.16:
            return ""
        gap = (s["bbox"][0] - spans[i-1]["bbox"][2]) / size if i else 0
        if gap > 3.05 or gap < -.15:
            return ""
        if gap >= .18 and not value.startswith(" ") and not text.endswith(" "):
            text += " "
        if s.get("text_sum"):
            if not .55 <= (baseline - s["origin"][1]) / size <= .8:
                return ""
            value = r"$\sum$"
        elif value.strip() == "ˆ" and i + 1 < len(spans):
            base = spans[i+1]
            if (not re.fullmatch(r"[A-Za-z]", base["text"]) or abs(base["size"] - size) > .1
                    or abs(base["origin"][1] - s["origin"][1]) > .15
                    or not s["bbox"][0] <= base["origin"][0] < s["bbox"][2] - .25 * size):
                return ""
            value = value.replace("ˆ", r"$\hat{" + base["text"] + "}$")
            i += 1
        elif abs(s["origin"][1] - baseline) > size * .12:
            # A synthesized leading space inherits the last script's
            # origin. It does not move the following full-size letters.
            if not (i and value.startswith(" ") and (spans[i-1]["size"] < .90 * size or spans[i-1].get("text_sum"))
                    and abs(spans[i-1]["origin"][1] - s["origin"][1]) < .1):
                return ""
        i += 1
        if i < len(spans) and spans[i]["size"] < .90 * size:
            if not (script := _script(spans, i, size, baseline, measurement=measurement)):
                return ""
            tex, i = script
            unit = re.search(r"(?<![a-zA-Z])(?:[kMG]?pc|[kcm]?m|[kMG]?Hz|[kMG]?yr|s|K)$", value)
            if (unit and (len(unit[0]) > 1 or re.search(r"\d\s*$", text + value[:unit.start()]))
                    and re.fullmatch(r"\^\{[+-]?\d{1,2}\}", tex)):
                if measurement:
                    value = value[:unit.start()] + "$" + unit[0] + tex + "$"
                    if text.endswith("$") and value.startswith("$"):
                        text += " "
                else:
                    value = value[:unit.start()] + r"$\mathrm{" + unit[0] + "}" + tex + "$"
            elif measurement and value.endswith("10") and (text + value[:-2]).rstrip().endswith("×") and (
                re.fullmatch(r"\^\{[+-]?\d{1,3}\}", tex)
            ):
                value = value[:-2] + "$10" + tex + "$"
            elif (measurement and tex.startswith("^{+") and "}_{-" in tex
                  and (number := re.search(r"[−+-]?\d+(?:\.\d+)?$", text + value))):
                text = (text + value)[:number.start()]
                value = "$" + number[0].replace("−", "-") + tex + "$"
            elif (measurement and value == ")" and re.fullmatch(r"\^\{[+-]?\d+(?:\.\d+)?\}", tex)
                  and (group := re.search(r"\((\$[^$()\s]{1,30}\$)$", text))):
                value = "$(" + group[1][1:-1] + ")" + tex + "$"
                text = text[:group.start()]
            elif value == ")" and tex.startswith("^") and (
                ratio := re.search(r"\(([A-Za-zα-ω])/(\$[a-zA-Z]_\{[a-zA-Z]{1,5}\}\$)$", text)
            ):
                value = "$(" + _symbol(ratio[1]) + "/" + ratio[2][1:-1] + ")" + tex + "$"
                text = text[:ratio.start()]
            elif re.search(r"(?<![A-Za-z])[a-zA-Zα-ωΑ-Ω]$", unicodedata.normalize("NFKC", value)):
                value = value[:-1] + "$" + _symbol(value[-1]) + tex + "$"
            else:
                return ""
            if text.endswith(r"$\sum$") and value.startswith("$"):
                # A math command next to a letter must not become a new
                # command, e.g. a sum and m cannot be spelled as '\summ'.
                text += " "
            if text.endswith("$") and value.startswith("$"):
                text = text[:-1]
                value = value[1:]
        text += value
    return " ".join(text.translate(_TRANSLATE).split())


def _rows(lines):
    """Join only a separated label or stacked scripts split by MuPDF."""
    rows = []
    for i, line in enumerate(lines):
        if rows:
            prev = rows[-1]["spans"]
            last, first = prev[-1], line["spans"][0]
            label = (i == 1 and _LABEL.fullmatch("".join(s["text"] for s in prev).strip())
                     and abs(last["origin"][1] - first["origin"][1]) < .2
                     and 0 <= first["bbox"][0] - last["bbox"][2] <= 2 * last["size"])
            stacked = (len(prev) > 1 and abs(last["bbox"][0] - first["bbox"][0]) < .5
                       and abs(last["size"] - first["size"]) < .1
                       and last["size"] < .82 * prev[-2]["size"]
                       and last["origin"][1] < prev[-2]["origin"][1] < first["origin"][1])
            # A pair of scripts or a justified gap can detach the next
            # symbol. Require consecutive, disjoint runs on one baseline.
            base = max(prev, key=lambda span: span["size"])
            continuation = (
                abs(base["origin"][1] - first["origin"][1]) < .15
                and abs(base["size"] - first["size"]) < .2
                and 0 <= first["bbox"][0] - max(s["bbox"][2] for s in prev) < 1.6 * base["size"]
                and (last["size"] < .82 * base["size"] or (len(line["spans"]) > 1
                     and line["spans"][1]["size"] < .82 * base["size"]))
            )
            if label or stacked or continuation:
                rows[-1] = {**rows[-1], "spans": prev + line["spans"],
                            "bbox": tuple(min(a, b) if j < 2 else max(a, b) for j, (a, b) in
                                          enumerate(zip(rows[-1]["bbox"], line["bbox"])))}
                continue
        rows.append(line)
    return rows


@dataclass(frozen=True)
class PrintedCaption:
    bbox: tuple[float, ...]
    rows: list[tuple[tuple[float, ...], str]]


def _flow(lines, candidates) -> PrintedCaption | None:
    if not 1 <= len(lines) <= 30 or not candidates or any(
        not line["spans"] or tuple(line["dir"]) != (1, 0) for line in lines
    ):
        return None
    short = len(lines) == 1
    lines = _rows(lines)
    if not short and len(lines) < 3:
        return None
    strings = ["".join(s["text"] for s in line["spans"]).strip() for line in lines]
    label = _LABEL.match(strings[0])
    if not label or any(_LABEL.match(t) or re.match(r"^(?:Table \d|#|!\[)", t, re.I) for t in strings[1:]):
        return None
    source = " ".join(strings)
    if ((not short and not source.endswith(".")) or len(re.findall("[a-zA-Z]{3,}", source)) < (4 if short else 12)
            or re.search(r"[\\$\x00-\x1f\x7f-\x9f\ufffd]", source)):
        return None
    left, top, _, _ = lines[0]["bbox"]
    bottom = lines[-1]["bbox"][3]
    aligned = [c for c in candidates if c["fig_no"] == int(label[1])
               and abs(c["bbox"][0] - left) < 2 and abs(c["bbox"][1] - top) < 2
               and abs(c["bbox"][3] - bottom) < 2]
    if len(aligned) != 1 or any(abs(line["bbox"][0] - left) > 2 for line in lines):
        return None
    sizes = Counter()
    for line in lines:
        for s in line["spans"]:
            sizes[round(s["size"], 1)] += len(s["text"].strip())
    size = sizes.most_common(1)[0][0]
    if not 5 <= size <= 20:
        return None
    output = []
    previous = None
    for line in lines:
        origins = Counter()
        for i, s in enumerate(line["spans"]):
            if s.get("text_sum"):
                continue
            if i and s["text"].startswith(" "):
                prior = line["spans"][i-1]
                if ((prior["size"] < .90 * size or prior.get("text_sum"))
                        and abs(prior["origin"][1] - s["origin"][1]) < .1):
                    continue
            if .90 <= s["size"] / size <= 1.16:
                origins[round(s["origin"][1], 1)] += len(s["text"].strip())
        if not origins:
            return None
        y = origins.most_common(1)[0][0]
        if previous is not None and not .85 <= (y - previous) / size <= 1.45:
            return None
        if not (value := _line(line["spans"], size, y)):
            return None
        output.append((tuple(line["bbox"]), value))
        previous = y
    if short and "$" not in output[0][1]:
        return None
    return PrintedCaption(tuple(aligned[0]["bbox"]), output)


def _operators(page, lines):
    targets = [s for line in lines for s in line["spans"] if len(s["text"]) == 1 and s["text"].strip()
               and re.fullmatch(r"CMEX\d{1,2}|txexs?", s.get("font", ""))]
    if not targets:
        return lines
    if page is None:
        return []
    origins = inline_sums(page, targets)
    if any(_key(s["font"], s["origin"]) not in origins for s in targets):
        return []
    marks = {id(s) for s in targets}
    return [{**row, "spans": [{**s, "text_sum": True} if id(s) in marks else s for s in row["spans"]]}
            for row in lines]


def caption_flow(lines: list[dict], candidates: list[dict] | None, *, page=None) -> PrintedCaption | None:
    """Return one caption with its physical rows. Ambiguity retains the ordinary rendering."""
    try:
        return _flow(_operators(page, lines), candidates)
    except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
        return None


def caption_offset(lines, panels) -> int:
    """A short axis label can share a PDF text block with the caption beneath it."""
    if not panels or len(lines) < 4:
        return 0
    for i, (rect, value) in enumerate(lines[:4]):
        if _LABEL.match(value):
            return i
        if len(value) > 12 or not any(panel.clip.contains(rect) for panel in panels):
            return 0
    return 0


def wraps_prose(first, second) -> bool:
    """Keep a wrapped word in the same raw paragraph when inline notation splits a line."""
    rect, before = first
    nxt, after = second
    if not before.endswith("-") or abs(rect.x0 - nxt.x0) > 2:
        return False
    if not (.45 * rect.height < nxt.y0 - rect.y0 < 1.8 * rect.height
            and re.search(r"\b[A-Za-z]{3,}-$", before) and re.match(r"^[a-z]{3,}", after)):
        return False
    return (all(len(re.findall(r"\b[A-Za-z]{2,}\b", s)) >= 5 for s in (before, after))
            and not re.search(r"[=≤≥$\\^_{}]|\b(?:Fig(?:ure)?|Table)\b", before + after))


def joined_comparisons(lines):
    """A subscript can split a prose condition just before its comparison sign."""
    joined = []
    expressions = set()
    try:
        for line in lines:
            spans = line.get("spans") or []
            if (not joined or not spans or line.get("verified_prose") or joined[-1].get("verified_prose")
                    or tuple(line["dir"]) != (1, 0) or tuple(joined[-1]["dir"]) != (1, 0)
                    or spans[0]["text"].strip() not in (">", "<", "≥", "≤")):
                joined.append(line)
                continue
            prev = joined[-1]
            left = prev["spans"]
            size, y = spans[0]["size"], spans[0]["origin"][1]
            if (not 5 <= size <= 20 or not left or not .6 <= left[-1]["size"] / size <= .82
                    or not 0 <= (spans[0]["bbox"][0] - left[-1]["bbox"][2]) / size < 1.5):
                joined.append(line)
                continue
            before, after = _line(left, size, y), _line(spans, size, y)
            parameter = re.search(r"\$[^$]+_\{[^{}]+\}\$$", before)
            if (not parameter or len(re.findall(r"[A-Za-z]{3,}", before[:parameter.start()])) < 2
                    or not re.match(r"[<>≥≤]\s*[-+−]?\d", after)
                    or len(re.findall(r"[A-Za-z]{3,}", after)) < 2
                    or re.search(r"[\x00-\x1f\ufffd]", before + after)):
                joined.append(line)
                continue
            expressions.add(parameter[0])
            joined[-1] = {**prev, "spans": left + spans, "verified_prose": True,
                          "printed_comparison": before + " " + after,
                          "bbox": (prev["bbox"][0], min(prev["bbox"][1], line["bbox"][1]),
                                   line["bbox"][2], max(prev["bbox"][3], line["bbox"][3]))}
        if not expressions:
            return lines
        # Keep the same notation in both the condition and its result.
        for i, line in enumerate(joined):
            if line.get("verified_prose") or tuple(line["dir"]) != (1, 0):
                continue
            spans = line["spans"]
            base = max(spans, key=lambda s: s["size"])
            rendered = _line(spans, base["size"], base["origin"][1])
            if (any(t in rendered for t in expressions) and re.search(r"[<>≥≤]\s*\d", rendered)
                    and len(re.findall(r"[A-Za-z]{3,}", rendered)) >= 3):
                joined[i] = {**line, "verified_prose": True, "printed_comparison": rendered}
        return joined
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return lines
