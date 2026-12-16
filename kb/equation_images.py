"""A source crop has a physical page and optional printed tag, never invented TeX."""
from __future__ import annotations

from dataclasses import dataclass
import re


_IMAGE = re.compile(
    r"!\[Equation(?: \(((?:[A-Z]\.)?[1-9]\d{0,3}[a-z]?)\))? from the original PDF\]"
    r"\(\./assets/(page_([1-9]\d{0,4})_eq_[1-9]\d{0,3}\.png)\)"
)


@dataclass(frozen=True)
class PrintedEquation:
    page: int
    tag: str
    asset: str

    @property
    def number(self) -> int:
        # A.2 and 2 belong to different sequences.
        return int(self.tag) if self.tag.isdecimal() else 0

    @property
    def label(self) -> str:
        return f"Equation ({self.tag})" if self.tag else "Equation"

    def markdown(self) -> str:
        return f"![{self.label} from the original PDF](./assets/{self.asset})"

    def locator(self) -> str:
        return f"{self.label} is preserved as a source image on page {self.page}. See the original PDF for exact notation."


def printed_equation(line: str, page: int | None) -> PrintedEquation | None:
    match = _IMAGE.fullmatch(line.strip())
    if not match or int(match[3]) != page:
        return None
    return PrintedEquation(page, match[1] or "", match[2])


def image_diagnostics(text: str) -> dict:
    if "from the original PDF](" not in text:
        return {}
    pages = []
    page = None
    fence = ""
    for line in text.splitlines():
        if fence:
            if line.strip().startswith(fence):
                fence = ""
        elif line.strip().startswith(("~~~", "\x60\x60\x60")):
            fence = line.strip()[:3]
        elif marker := re.fullmatch(r"<!--\s*kb_page:\s*(\d{1,5})\s*-->", line.strip()):
            page = int(marker[1])
        elif printed_equation(line, page):
            pages.append(page)
    return {"printed_equation_images": len(pages), "printed_equation_pages": sorted(set(pages))} if pages else {}


def indexed_image(hit: dict) -> PrintedEquation | None:
    """Validate the tag, single page and asset together before a scoped lookup."""
    meta = hit.get("meta") or {}
    tag = meta.get("printed_equation_tag")
    page = meta.get("page_start")
    files = meta.get("equation_assets")
    if (not isinstance(tag, str) or not tag or type(page) is not int
            or type(meta.get("page_end")) is not int or meta.get("page_end") != page
            or meta.get("cite_policy") != "locate_only" or meta.get("evidence_ready") is False
            or meta.get("conversion_fallback_kinds") != ["equation_image"]
            or not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], str)):
        return None
    item = PrintedEquation(page, tag, files[0])
    if (printed_equation(item.markdown(), page) != item or hit.get("text") != item.locator()
            or meta.get("equation_numbers", []) != ([item.number] if item.number else [])):
        return None
    return item


def location_only(hit: dict) -> PrintedEquation | None:
    """An image lookup may authorize navigation, never a quotation or a formula claim."""
    meta = hit.get("meta") or {}
    if (meta.get("local_equation_image") is not True or meta.get("local_numbered_estimate")
            or meta.get("evidence_status") != "image_only" or not (item := indexed_image(hit))
            or item.tag != meta.get("equation_tag") or item.asset != meta.get("asset_name")):
        return None
    return item
