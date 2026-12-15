"""Bind reader markers to the bibliography of the surrounding document section."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.reference_index import build_reference_catalog_from_md
from kb.reference_sections import ReferenceScope, reference_scopes


_READER_BODY_CITATION_RE = re.compile(
    r"(?<!!)\[([Rr]?\d{1,4}(?:\s*[,，、;；\-–—−]\s*[Rr]?\d{1,4})*)\](?!\()",
)


def _reader_references_heading_line_index(lines: list[str]) -> int | None:
    for idx, line in enumerate(lines):
        text = str(line or "").strip()
        if re.match(r"^#{1,6}\s*(?:references|bibliography|参考文献)\b", text, flags=re.I):
            return idx
    return None


def _reader_first_body_heading_index(lines: list[str]) -> int:
    for idx, line in enumerate(lines):
        text = str(line or "").strip()
        if re.match(r"^#{2,6}\s+\S", text):
            return idx
    return 0


def _expand_reader_citation_body(body: str) -> list[int]:
    matches = list(re.finditer(r"[Rr]?\d{1,4}", str(body or "")))
    out: list[int] = []
    idx = 0
    while idx < len(matches):
        current = matches[idx]
        try:
            start_num = int(re.sub(r"^[Rr]", "", current.group(0)))
        except Exception:
            idx += 1
            continue
        nxt = matches[idx + 1] if idx + 1 < len(matches) else None
        if nxt is not None:
            sep = str(body or "")[current.end():nxt.start()]
            try:
                end_num = int(re.sub(r"^[Rr]", "", nxt.group(0)))
            except Exception:
                end_num = 0
            if re.fullmatch(r"\s*[-–—−]\s*", sep or "") and start_num > 0 and end_num >= start_num and (end_num - start_num) <= 64:
                out.extend(range(start_num, end_num + 1))
                idx += 2
                continue
        if start_num > 0:
            out.append(start_num)
        idx += 1
    return out


def _reader_body_cited_reference_numbers(md_text: str, *, known_ref_nums: set[int]) -> list[int]:
    if not known_ref_nums:
        return []
    lines = str(md_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not lines:
        return []
    start_idx = _reader_first_body_heading_index(lines)
    refs_idx = _reader_references_heading_line_index(lines)
    end_idx = refs_idx if refs_idx is not None and refs_idx > start_idx else len(lines)
    body = "\n".join(lines[start_idx:end_idx])
    if not body:
        return []
    max_known = max(known_ref_nums)
    max_allowed = min(600, max_known + 5)
    nums: set[int] = set()
    for match in _READER_BODY_CITATION_RE.finditer(body):
        for num in _expand_reader_citation_body(match.group(1)):
            if 1 <= int(num) <= max_allowed:
                nums.add(int(num))
    return sorted(nums)


@dataclass(frozen=True)
class ReaderReference:
    scope: ReferenceScope
    number: int
    entry: dict
    cited: bool
    scoped: bool
    next_scope_line: int = 0

    @property
    def heading(self) -> str:
        return "References" if self.scope.key == "main" else "Supplementary materials / References"

    def fields(self) -> dict:
        details = {
            k: self.entry[k] for k in ("page_start", "page_end", "reference_entry_id", "synthetic_reference_number")
            if self.entry.get(k)
        }
        if self.scoped:
            details.update(reference_scope=self.scope.key, reference_scope_line=self.scope.line)
            if self.next_scope_line:
                details["reference_next_scope_line"] = self.next_scope_line
        return details


def reader_references(markdown: str) -> list[ReaderReference]:
    scopes = reference_scopes(markdown)
    main = build_reference_catalog_from_md(markdown)
    references = []
    catalogs = [main, *main.get("supplementary_sections", [])]
    for pos, (group, catalog) in enumerate(zip(scopes, catalogs)):
        # Preserve the next boundary even when its list is empty or falls
        # outside the record limit. Ordinals must not leak across that line.
        stop = scopes[pos + 1].line if pos + 1 < len(scopes) else 0
        # An author-year list still belongs in the catalog and the rendered
        # Markdown. Its internal IDs are not printed [n] links. They must
        # neither generate reader cards nor exhaust a later section's quota.
        rows = catalog["refs"]
        by_number = {int(item["reference_number"]): item for item in rows
                     if not item.get("synthetic_reference_number")}
        if not by_number:
            continue
        known = set(by_number)
        synthetic = any(z.get("synthetic_reference_number") for z in rows)
        cited = set() if synthetic else set(_reader_body_cited_reference_numbers(group.text, known_ref_nums=known))
        for n in sorted(known | cited):
            references.append(ReaderReference(group, n, by_number.get(n, {}), n in cited, len(scopes) > 1, stop))
            if len(references) == 600:
                return references
    return references
