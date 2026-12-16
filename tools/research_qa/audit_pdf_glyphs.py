"""Check actual rendered boxes against the fixed fixture's PDF text layer."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path


class NoUniquePassage(ValueError):
    """The text layer cannot independently identify exactly one passage."""


class IncompleteSelection(ValueError):
    """The highlighted glyph set differs from the unique passage."""


def _letters(value: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", value).casefold() if ch.isalnum())


_SCRIPT = re.compile(
    r"\$(?:([0-9]{1,6})\^\{([+-]?[0-9]{1,3}|[A-Za-z])\}|([A-Za-z])_\{([A-Za-z0-9]+(?:,[A-Za-z0-9]+)?)\})\$"
)


def _verify_scripts(quote: str, start: int, glyphs: list, boxes: list) -> dict:
    """Check the printed signs, commas, case and script baselines independently of the locator."""
    offsets = [i for i, (c, *_) in enumerate(glyphs) for _ in _letters(c)]
    superscripts = subscripts = checked = 0
    displacements = []
    for token in _SCRIPT.finditer(quote):
        raised = token[1] is not None
        base, script = (token[1], token[2]) if raised else (token[3], token[4])
        first = start + len(_letters(quote[:token.start()]))
        last = first + len(_letters(base + script)) - 1
        selected = glyphs[offsets[first]:offsets[last] + 1]
        if "".join(g[0] for g in selected).replace("−", "-") != base + script:
            raise IncompleteSelection("Printed notation differs in case, sign, punctuation or spacing")
        _, _, y, size = selected[0]
        for i, (_, (cx, cy), baseline, font_size) in enumerate(selected):
            if not any(x <= cx <= x + w and top <= cy <= top + h for x, top, w, h in boxes):
                raise IncompleteSelection("A printed sign or script falls outside the rendered boxes")
            if i < len(base):
                if abs(y - baseline) > .1 * size:
                    raise IncompleteSelection("The base itself is split across baselines")
                continue
            delta = (y - baseline) * (1 if raised else -1)
            if not (0 < font_size < .9 * size and .1 * size <= delta <= .8 * size):
                raise IncompleteSelection("The source does not support this script direction and size")
            displacements.append(delta)
            checked += 1
        superscripts += int(raised)
        subscripts += int(not raised)
    if not displacements:
        return {}
    return dict(superscripts=superscripts, subscripts=subscripts, script_glyphs=checked,
                min_shift_mpt=round(1000 * min(displacements)), max_shift_mpt=round(1000 * max(displacements)))


def check_centers(pdf: Path, number: int, quote: str, boxes: list[list[float]]) -> dict[str, int]:
    """Independent of passage selection. Count omissions and spillover on unique test quotes."""
    import fitz

    letters, centers = [], []
    glyphs = [] if _SCRIPT.search(quote) else None
    with fitz.open(pdf) as document:
        page = document[number - 1]
        width, height = page.rect.width, page.rect.height
        rotation = page.rotation_matrix
        blocks = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
        for block in blocks:
            for line in block.get("lines", ()):
                for span in line["spans"]:
                    for char in span["chars"]:
                        value = _letters(char["c"])
                        if not value and glyphs is None:
                            continue
                        x0, y0, x1, y1 = char["bbox"]
                        pt = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2) * rotation
                        center = (pt.x / width, pt.y / height)
                        if glyphs is not None:
                            glyphs.append((char["c"], center, char["origin"][1], span["size"]))
                        letters.append(value)
                        centers.extend([center] * len(value))

    text, target = "".join(letters), _letters(quote)
    start = text.find(target)
    if not target or start < 0 or text.find(target, start + 1) >= 0:
        raise NoUniquePassage("This fixture requires a unique alphanumeric passage on its physical page")
    expected = set(range(start, start + len(target)))
    marked = set()
    for left, top, w, h in boxes:
        if not (-0.001 <= left < left + w <= 1.001 and -0.001 <= top < top + h <= 1.001):
            raise ValueError("Rendered highlight is outside the PDF frame")
        marked.update(i for i, (x, y) in enumerate(centers) if left <= x <= left + w and top <= y <= top + h)
    missing, extra = len(expected - marked), len(marked - expected)
    if missing or extra:
        raise IncompleteSelection(f"PDF selection missed {missing} and included {extra} other character centers")
    scripts = _verify_scripts(quote, start, glyphs, boxes) if glyphs is not None else {}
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
