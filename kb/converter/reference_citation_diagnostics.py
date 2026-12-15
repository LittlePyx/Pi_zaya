from __future__ import annotations

import re

from kb.inpaper_citation_grounding import iter_inpaper_numeric_citations, parse_ref_num_set


_ARRAY_CONTEXT = re.compile(
    r"(?:channels?|heads?|blocks?|dimensions?|sizes?|resolutions?|widths?|depths?|"
    r"batch\s+sizes?|sequence\s+lengths?|kernel\s+sizes?|strides?|values?)"
    r"\s+(?:are|is|=)\s*$", re.IGNORECASE,
)
_TRAINING_INTERVAL = re.compile(
    r"(?:noise[-\s]+levels?\s+range\s+[A-Za-z]|"
    r"pre[-\s]+trained\s+model\s+on\s+[A-Za-z])\s*=\s*$", re.IGNORECASE,
)


def plausible_reference_citation_indices(body: str) -> set[int]:
    """Bibliography diagnostics exclude declared arrays and training intervals."""
    cited: set[int] = set()
    for spec, start, _end, _style in iter_inpaper_numeric_citations(body):
        prefix = str(body or "")[max(0, int(start) - 96):int(start)]
        if _ARRAY_CONTEXT.search(prefix) or re.search(r"(?:\\in|∈|range\s+of)\s*$", prefix, re.I):
            continue
        if re.fullmatch(r"\s*\d+\s*,\s*\d+\s*", spec) and _TRAINING_INTERVAL.search(prefix):
            continue
        # A comma-separated physical coordinate grid with an explicit
        # trailing unit is not a list of reference numbers.
        if (re.fullmatch(r"\s*\d+(?:\s*,\s*\d+){2,}\s*", spec)
                and re.match(r"\]?\s*(?:[hkM]?Pa|[kMG]?Hz|[cmk]?m|[muμ]?s|K|°C)\b", body[_end:_end + 20])):
            continue
        cited.update(parse_ref_num_set(spec, max_items=256))
    return cited


def _reference_map_missing_numbers(ref_map: dict[int, str]) -> list[int]:
    refs: set[int] = set()
    for raw_key, raw_value in (ref_map if isinstance(ref_map, dict) else {}).items():
        try:
            n = int(raw_key)
        except Exception:
            continue
        if n <= 0 or not str(raw_value or "").strip():
            continue
        refs.add(n)
    if len(refs) < 8:
        return []
    first = min(refs)
    last = max(refs)
    if first != 1 or last < 8:
        return []
    return sorted(int(n) for n in (set(range(first, last + 1)) - refs))


def _reference_gap_is_material(ref_map: dict[int, str]) -> bool:
    missing = _reference_map_missing_numbers(ref_map)
    if not missing:
        return False
    last = 0
    for raw_key in (ref_map if isinstance(ref_map, dict) else {}).keys():
        try:
            last = max(last, int(raw_key))
        except Exception:
            continue
    if last < 8:
        return False
    # A small tail gap can come from intentionally omitted supplement-only refs.
    # Interior gaps are almost always conversion damage.
    return any(int(n) < last for n in missing)


def _reference_map_has_short_truncated_entries(ref_map: dict[int, str]) -> bool:
    rows: list[tuple[int, str]] = []
    for raw_key, raw_value in (ref_map if isinstance(ref_map, dict) else {}).items():
        try:
            n = int(raw_key)
        except Exception:
            continue
        text = re.sub(r"\s+", " ", str(raw_value or "")).strip()
        if n > 0 and text:
            rows.append((n, text))
    if len(rows) < 8:
        return False
    bad_short = 0
    for _, text in sorted(rows):
        body = re.sub(r"^\s*(?:\[\s*\d{1,4}\s*\]|\d{1,4}[.)])\s*", "", text).strip(" .;:,")
        if not body:
            continue
        if re.search(r"\barXiv:\s*(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?\b", body, re.I):
            continue
        if re.search(r"\b(?:18|19|20)\d{2}\b|https?://|www\.|\bdoi\s*:|10\.\d{4,9}/", body, flags=re.IGNORECASE):
            continue
        if re.search(
            r"\b(?:journal|proceedings?|proc\.?|ieee|acm|spie|springer|wiley|opt\.?|optics?|"
            r"photonics?|phys\.?|nature|science|letters?|review|commun\.?|express|trans\.?)\b"
            r".*(?:\b\d{1,4}\s*,\s*)?[A-Za-z]?\d{3,}\s*$",
            body,
            flags=re.IGNORECASE,
        ):
            continue
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", body)
        # A bibliography entry that reaches the next PDF page can be much
        # longer than the compact-entry heuristic below while still ending in
        # a converter-owned line-wrap hyphen (for example ``view syn-``).
        # Treat that terminal hyphen as sufficient evidence of truncation so
        # the source-backed reference rebuild gets a chance to join the tail.
        if body.endswith("-") and len(words) >= 4:
            return True
        if len(body) <= 32 and len(words) <= 5 and re.search(r"\bet\s+al\.?$", body, flags=re.IGNORECASE):
            return True
        if (
            len(body) <= 140
            and len(words) >= 4
            and (
                body.endswith(("-", ","))
                or re.search(r"\b(?:a|an|and|based|for|from|in|of|on|over|the|to|using|with)\s*$", body, re.IGNORECASE)
            )
        ):
            bad_short += 1
            continue
        if len(body) <= 90 and len(words) >= 4:
            bad_short += 1
    return bad_short >= 2
