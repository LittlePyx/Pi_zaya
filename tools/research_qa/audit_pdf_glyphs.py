"""Check actual rendered boxes against the fixed fixture's PDF text layer."""
from __future__ import annotations

import unicodedata
from pathlib import Path


class NoUniquePassage(ValueError):
    """The text layer cannot independently identify exactly one passage."""


class IncompleteSelection(ValueError):
    """The highlighted glyph set differs from the unique passage."""


def _letters(value: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", value).casefold() if ch.isalnum())


def check_centers(pdf: Path, number: int, quote: str, boxes: list[list[float]]) -> dict[str, int]:
    """Independent of passage selection. Count omissions and spillover on unique test quotes."""
    import fitz

    letters, centers = [], []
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
                        if not value:
                            continue
                        x0, y0, x1, y1 = char["bbox"]
                        pt = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2) * rotation
                        letters.append(value)
                        centers.extend([(pt.x / width, pt.y / height)] * len(value))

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
    return {"alphanumeric": len(target), "digits": sum(c.isdigit() for c in target)}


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


def check_cards(client, conv: str, hits: list[dict], pdf_dir: Path) -> list[dict]:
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
        row.update(glyph_verdict(pdf, number, quote, kind, boxes))
        rows.append(row)
    return rows
