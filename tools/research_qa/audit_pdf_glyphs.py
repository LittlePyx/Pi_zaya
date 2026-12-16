"""Check actual rendered boxes against the fixed fixture's PDF text layer."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from tools.research_qa.printed_script_audit import printed_operators, project, summation_origins


class NoUniquePassage(ValueError):
    """The text layer cannot independently identify exactly one passage."""


class IncompleteSelection(ValueError):
    """The highlighted glyph set differs from the unique passage."""


def _letters(value: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", value).casefold() if ch.isalnum())


_SCRIPT = re.compile(
    r"\$(?:([0-9]{1,6})\^\{([+-]?[0-9]{1,3}|[A-Za-z])\}|([A-Za-z])_\{([A-Za-z0-9]+(?:,[A-Za-z0-9]+)?)\})\$"
)


def _verify_scripts(quote: str, start: int, glyphs: list, boxes: list, *, operators=()) -> dict:
    """Check the printed signs, commas, case and script baselines independently of the locator."""
    text, scripts, sums = project(quote)
    offsets = [i for i, (c, *_) in enumerate(glyphs) for _ in _letters(c)]
    superscripts = subscripts = checked = 0
    displacements = []

    def visible(pt):
        if not any(x <= pt[0] <= x + w and top <= pt[1] <= top + h for x, top, w, h in boxes):
            raise IncompleteSelection("A printed sign or script falls outside the rendered boxes")

    for at in sums:
        pos = offsets[start + len(_letters(text[:at]))]
        if pos not in operators or glyphs[pos][0] != "P":
            raise IncompleteSelection("A literal letter cannot prove the printed summation operator")
        visible(glyphs[pos][1])
    comparisons = 0
    for op in re.finditer("[><]∼", text):
        right = start + len(_letters(text[:op.start()]))
        if not 0 < right < len(offsets):
            raise IncompleteSelection("A stacked inequality needs both operands")
        between = [g for g in glyphs[offsets[right-1]+1:offsets[right]] if not g[0].isspace()]
        if "".join(g[0] for g in between) != op[0]:
            raise IncompleteSelection("Wrong comparison direction or missing tilde")
        (_, top, y, size), (_, bottom, low, small) = between
        if (abs(top[0] - bottom[0]) > .001 or abs(size - small) > .1 * size
                or not .2 * size < low - y < .5 * size):
            raise IncompleteSelection("Side-by-side signs are not a stacked comparison")
        visible(top)
        visible(bottom)
        comparisons += 1
    for token in scripts:
        expected = token.base + token.upper + token.lower
        first = start + len(_letters(text[:token.at]))
        last = first + len(_letters(expected)) - 1
        if last >= len(offsets):
            raise IncompleteSelection("Printed notation ends early")
        # A signed base, a parenthesized exponent or a star index can
        # begin or end outside the alphanumeric lookup interval.
        lead = len(expected) - len(expected.lstrip("-+−)"))
        trail = len(expected) - len(expected.rstrip("∗"))
        selected = glyphs[offsets[first]-lead:offsets[last] + 1+trail]
        spelling = str.maketrans({"−": "-", "Ω": "Ω", "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl"})
        if "".join(g[0] for g in selected).translate(spelling) != expected:
            raise IncompleteSelection("Printed notation differs in case, sign, punctuation or spacing")
        _, _, y, size = selected[0]
        pos = 0
        for char, center, baseline, font_size in selected:
            visible(center)
            index = pos - len(token.base)
            pos += len(char.translate(spelling))
            if index < 0:
                if abs(y - baseline) > .1 * size:
                    raise IncompleteSelection("The base itself is split across baselines")
                continue
            delta = (y - baseline) * (1 if index < len(token.upper) else -1)
            if not (0 < font_size < .9 * size and .1 * size <= delta <= .8 * size):
                raise IncompleteSelection("The source does not support this script direction and size")
            displacements.append(delta)
            checked += 1
        superscripts += bool(token.upper)
        subscripts += bool(token.lower)
    report = {"summations": len(sums)} if sums else {}
    if comparisons:
        report["stacked_comparisons"] = comparisons
    if displacements:
        report.update(superscripts=superscripts, subscripts=subscripts, script_glyphs=checked,
                      min_shift_mpt=round(1000 * min(displacements)), max_shift_mpt=round(1000 * max(displacements)))
    return report


def check_centers(pdf: Path, number: int, quote: str, boxes: list[list[float]]) -> dict[str, int]:
    """Independent of passage selection. Count omissions and spillover on unique test quotes."""
    import fitz

    letters, centers = [], []
    caption = re.match(r"^\*\*Figure (S?\d{1,3}[a-z]?)\.\*\*\s+", quote)
    starts = set()
    signs = []
    projected, tokens, sums = project(quote)
    glyphs = [] if tokens or sums or r"\gtrsim" in quote or r"\lesssim" in quote else None
    operators = set()
    with fitz.open(pdf) as document:
        page = document[number - 1]
        width, height = page.rect.width, page.rect.height
        rotation = page.rotation_matrix
        origins = summation_origins(page) if sums else set()
        blocks = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
        for block in blocks:
            for line in block.get("lines", ()):
                if caption:
                    row = "".join(c["c"] for span in line["spans"] for c in span["chars"])
                    if re.match(r"^\s*(?:Fig|FIG)\.\s*" + re.escape(caption[1]) + r"\.\s*", row):
                        starts.add(len(centers))
                for span in printed_operators(page, line)["spans"]:
                    for char in span["chars"]:
                        is_sum = sums and (span["font"], char["origin"]) in origins
                        literal = "P" if is_sum else char["c"]
                        value = _letters(literal)
                        if not value and glyphs is None and not char.get("checked_operator"):
                            continue
                        x0, y0, x1, y1 = char["bbox"]
                        pt = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2) * rotation
                        center = (pt.x / width, pt.y / height)
                        if char.get("checked_operator"):
                            signs.append((len(centers), char["c"], center))
                        if glyphs is not None:
                            if is_sum:
                                operators.add(len(glyphs))
                            glyphs.append((literal, center, char["origin"][1], span["size"]))
                        letters.append(value)
                        centers.extend([center] * len(value))

    text, target = "".join(letters), _letters(projected)
    start = text.find(target)
    if starts:
        # Require the exact abbreviated label at the start of a physical
        # row. A second possible full or abbreviated match fails the audit.
        short = quote.replace("**Figure ", "Fig. ", 1)
        label = _letters(project(short)[0])
        matches = [i for i in starts if text.startswith(label, i)]
        if len(matches) > 1 or (matches and start >= 0):
            raise NoUniquePassage("Ambiguous full and abbreviated figure labels")
        if matches:
            start, target, quote = matches[0], label, short
            if text.find(label) != start:
                raise NoUniquePassage("An in-text label also matches the caption")
    if not target or start < 0 or text.find(target, start + 1) >= 0:
        raise NoUniquePassage("This fixture requires a unique alphanumeric passage on its physical page")
    for pos, symbol, (x, y) in signs:
        if start < pos < start + len(target):
            spelling = project(quote)[0]
            if not any(c == symbol and len(_letters(spelling[:i])) == pos - start for i, c in enumerate(spelling)):
                raise IncompleteSelection("Missing or changed printed operator")
            if not any(a <= x <= a + w and b <= y <= b + h for a, b, w, h in boxes):
                raise IncompleteSelection("Missing operator in the displayed highlight")
    expected = set(range(start, start + len(target)))
    marked = set()
    for left, top, w, h in boxes:
        if not (-0.001 <= left < left + w <= 1.001 and -0.001 <= top < top + h <= 1.001):
            raise ValueError("Rendered highlight is outside the PDF frame")
        marked.update(i for i, (x, y) in enumerate(centers) if left <= x <= left + w and top <= y <= top + h)
    missing, extra = len(expected - marked), len(marked - expected)
    if missing or extra:
        raise IncompleteSelection(f"PDF selection missed {missing} and included {extra} other character centers")
    scripts = _verify_scripts(quote, start, glyphs, boxes, operators=operators) if glyphs is not None else {}
    return {"alphanumeric": len(target), "digits": sum(c.isdigit() for c in target), **scripts}


def glyph_verdict(pdf: Path, number: int, quote: str, kind: str, boxes: list[list[float]]) -> dict:
    """Report the same independent glyph checks for citations and manual navigation."""
    if (kind not in {"none", "ambiguous", "partial", "passage"}
            or bool(boxes) != (kind in {"partial", "passage"})):
        raise ValueError("Highlight status disagrees with its boxes")
    row = {"verified": False}
    try:
        row.update(check_centers(pdf, number, quote, boxes))
    except NoUniquePassage:
        row["reason"] = "no_unique_sequence"
    except IncompleteSelection:
        if kind == "passage":
            raise
        row["reason"] = "incomplete"
    else:
        # A partial locator may reach every alphanumeric centre while
        # still missing signs or punctuation. Keep the API's status.
        row["verified"] = kind == "passage"
    return row


def check_cards(client, conv: str, hits: list[dict], pdf_dir: Path, *, parameter: bool = False) -> list[dict]:
    """Use the saved reader quotes and real page-info API, without launching a browser."""
    from kb.evidence_precision import cited_passage

    page = client.get(f"/api/conversations/{conv}/messages_page")
    page.raise_for_status()
    packet = page.json()["messages"][-1]["meta"]["paper_guide_contracts"]["render_packet"]
    rows = []
    for card in packet["cite_details"]:
        rank = card["answer_hit_num"]
        if not 1 <= rank <= len(hits):
            raise ValueError("Unknown PDF card candidate")
        hit = hits[rank - 1]
        source, number = Path(card["source_path"]), card["page_start"]
        quote = card["reader_evidence_quote"]
        if (str(source) != hit["meta"]["source_path"] or number != hit["meta"]["page_start"]
                or quote != cited_passage(hit)[:900].strip() or not quote):
            raise ValueError("Reader card changed the source, page or quote")
        info = client.get("/api/figures/page-info", params={
            "source_path": str(source), "page": number, "highlight_text": quote,
        })
        info.raise_for_status()
        body = info.json()
        pdf = pdf_dir / source.with_suffix(".pdf").name
        if not body["available"] or body["pdf_name"] != pdf.name or body["page"] != number:
            raise ValueError("Page locator changed the edition or page")
        kind = body["highlight_match_kind"]
        boxes = [[box[k] for k in ("x", "y", "w", "h")] for box in body["highlight_boxes"]]
        row = {"rank": rank, "page": number, "match": kind, "boxes": len(boxes)}
        if parameter and kind == "passage":
            from tools.research_qa.audit_estimate_table import check_row

            row.update(check_row(pdf, number, quote, boxes), verified=True)
        else:
            row.update(glyph_verdict(pdf, number, quote, kind, boxes))
        rows.append(row)
    return rows
