"""Check heading-only changes against the original document without exporting its text."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

from tools.research_qa.converted_evidence_audit import split_pages


def _key(title: str) -> str:
    value = re.sub(r"^(?:[A-Z]|\d+(?:\.\d+)*)\.?\s+", "", title)
    return "".join(unicodedata.normalize("NFKC", value).casefold().split()).replace("’", "'")


def _headings(text: str, count: int) -> list[tuple[int, str]]:
    return [(n, _key(s)) for n, page in enumerate(split_pages(text, count), 1)
            for s in re.findall(r"^#{1,6} +(.+)$", page, re.M)]


def _verify_changes(text: str, output: str, changes: dict[int, str], outline: list, count: int) -> dict:
    original = text.splitlines(keepends=True)
    repaired = output.splitlines(keepends=True)
    if len(original) != len(repaired) or set(changes) != {i for i, (a, b) in enumerate(zip(original, repaired)) if a != b}:
        raise ValueError("Unexpected heading repair locations")
    records = []
    page = 0
    for i, line in enumerate(original):
        if m := re.fullmatch(r"<!--\s*kb_page:\s*(\d+)\s*-->", line.strip()):
            page = int(m[1])
        if i in changes:
            if not page or re.sub(r"^#{2,6} +", "", line) != repaired[i]:
                raise ValueError("Repair changed source text or the document title")
            records.append(dict(page=page, line=i + 1, reason=changes[i],
                                sha256=sha256(line.encode("utf8")).hexdigest()))
    before, after = _headings(text, count), _headings(output, count)
    if len(before) - len(after) != len(changes):
        raise ValueError("Heading count does not agree with the change list")
    # Count only exact normalized titles on the bookmark's physical page.
    # A bookmark on a neighboring page is neither credited nor moved.
    locations = {(n, _key(label)) for _, label, n in outline if n > 0}
    if locations & set(before) != locations & set(after):
        raise ValueError("A previously matched section lost its heading")
    return dict(before=len(before), after=len(after), bookmarks=len(outline),
                matched=len(locations & set(after)), reasons=dict(Counter(changes.values())), changes=records)


def _content(md: str) -> str:
    return "".join(re.sub(r"^#{1,6} +", "", md, flags=re.M).split())


def audit(text: str, source: Path, *, md: Path, repair: bool) -> dict:
    import fitz

    from kb.chunking import chunk_markdown
    from kb.converter.pdf_heading_evidence import heading_repairs

    with fitz.open(str(source)) as doc:
        edits = heading_repairs(text, doc)
        result = edits.apply(text)
        if heading_repairs(result, doc).diagnostics():
            raise ValueError("Repeated verification changed the result")
        demoted = edits.apply(text, include_sections=False)
        summary = _verify_changes(text, demoted, edits.demotions, doc.get_toc(), len(doc))
        summary["after_demotions"] = summary["after"]
        summary["after"] = len(_headings(result, len(doc)))
        summary["matched_after"] = len({(n, _key(t)) for _, t, n in doc.get_toc()} & set(_headings(result, len(doc))))
        if (summary["after"] != summary["after_demotions"] + len(edits.sections)
                or _content(demoted) != _content(result)):
            raise ValueError("Subsection boundaries changed original content")
        summary["reasons"] = edits.diagnostics()
        groups = text.splitlines(keepends=True)
        for i, (_, _, body) in edits.sections.items():
            page = len(re.findall(r"<!--\s*kb_page:\s*\d+\s*-->", "".join(groups[:i])))
            summary["changes"].append(dict(page=page, line=i + 1, reason="split_title" if body else "bare_title",
                                           sha256=sha256(groups[i].encode("utf8")).hexdigest()))
    summary["before_chunks"] = len(chunk_markdown(text, str(md)))
    summary["after_chunks"] = len(chunk_markdown(result, str(md)))
    summary["before_sha256"] = sha256(text.encode("utf8")).hexdigest()
    summary["after_sha256"] = sha256(result.encode("utf8")).hexdigest()
    if repair and summary["changes"]:
        from kb.converter.quality_repair import repair_markdown_text

        fixed = repair_markdown_text(md, text, source_pdf_path=source, issue_codes=["prose_fidelity"])
        diagnosis = fixed["source_quality_before"]["source_heading_repairs"]
        if diagnosis != summary["reasons"] or fixed["source_quality_after"]["source_heading_repairs"]:
            raise ValueError("Source diagnostics disagree with the repair")
        summary["repair_matches"] = fixed["repaired_text"] == result
        summary["repair_sha256"] = sha256(fixed["repaired_text"].encode("utf8")).hexdigest()
    return summary
