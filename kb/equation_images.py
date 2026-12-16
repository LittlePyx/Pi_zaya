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
