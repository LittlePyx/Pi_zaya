"""Check whether the PDF's own font runs explain spacing in a converted quote."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator


_QUOTES = str.maketrans("‘’“”", "''\"\"")
_NOTATION = re.compile(
    r"\$10\^\{([+-]?\d{1,3})\}\$|\$([A-Za-z])_\{([A-Za-z0-9]{1,6}(?:,[A-Za-z0-9]{1,2})?)\}\$"
    r"|\$(\d{1,6})\^\{([A-Za-z])\}\$"
)
# Accept only a wrap within a Latin word, never numbers or separate blocks.
WORD_WRAP = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_KEPT_WRAP = re.compile(r"(?<=[A-Za-z])-\s+(?=[a-z])")
_MIN_LAYOUT_CHARACTERS = 12
_CAPTION = re.compile(r"^\*\*((?:Figure|Table) S?\d{1,3}[a-z]?)\.\*\*\s+(?=\S)")
_LINKED_EXPONENT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?[eE]) ([-−+]) (\d{1,3})\((Figure|Table)(\d{1,3}[a-z]?)\)"
)
_SPLIT_PANEL = re.compile(
    r"(?m)^\*\*Figure (\d{1,3})\.\*\* ([a-z](?:[-–—][a-z])?)"
    r"(?= (?:show|depict|illustrate|compare|present|summarize)s?\b)"
)
_REFERENCE_RUN = re.compile(r"\[[1-9]\d{0,2}(?:,[1-9]\d{0,2}){2,24}\]")
_LABELED_CUTOFF = re.compile(r"(?<=[A-Za-z0-9]): ([<>]) (?=(?:19|20)\d{2}\b)")
_MAX_COMPARISONS = 500_000


def printed_phrases(quote: str) -> Iterator[str]:
    """Reverse only documented converter spellings. Verify every variant on the physical page."""
    yield quote
    # The converter normalizes a dash only inside a numbered citation range.
    ranges = re.sub(r"\[([1-9]\d{0,2})-([1-9]\d{0,2})\]", r"[\1–\2]", quote)
    if ranges != quote:
        yield ranges
    # Inline references and labeled year cutoffs can be respaced during
    # conversion. Never strip arbitrary whitespace inside a number or sign.
    references = _REFERENCE_RUN.sub(lambda m: m[0].replace(",", ", "), quote)
    cutoffs = _LABELED_CUTOFF.sub(r":\1", quote)
    if references != quote:
        yield references
    if cutoffs != quote:
        yield cutoffs
        if references != quote:
            yield _LABELED_CUTOFF.sub(r":\1", references)
    # The importer compacts isolated sigma levels. Do not split a
    # decimal, alter the direction, or treat Latin s as a Greek sigma.
    sigma = re.sub(r"(?<=\d)σ(?=[\s.,;)!\]]|$)", " σ", quote)
    if sigma != quote:
        yield sigma
    # Legacy caption cleanup split the panel suffix from a linked number
    # inside prose. Check both readings against the full page for ambiguity.
    panel = _SPLIT_PANEL.search(quote)
    if panel and not _SPLIT_PANEL.search(quote, panel.end()):
        for separator in ("", ". ", ": "):
            label = f"Figure {panel[1]}{separator}{panel[2]}"
            yield quote[:panel.start()] + label + quote[panel.end():]
    if label := _CAPTION.match(quote):
        for punctuation in (":", ".", " |"):
            yield label[1] + punctuation + " " + quote[label.end():]
        if label[1].startswith("Figure "):
            for short in ("Fig. ", "FIG. "):
                yield label[1].replace("Figure ", short, 1) + ". " + quote[label.end():]
    # Earlier conversions sometimes compacted a parenthesized figure reference
    # into a split scientific-notation token. Demand the whole printed token.
    match = _LINKED_EXPONENT.search(quote)
    if match and not _LINKED_EXPONENT.search(quote, match.end()):
        mantissa, sign, exponent, kind, number = match.groups()
        for printed in ("-−" if sign in "-−" else "+"):
            token = f"{mantissa}{printed}{exponent} ({kind} {number})"
            yield quote[:match.start()] + token + quote[match.end():]


class TooManyLayoutMatches(ValueError):
    """A highly repetitive page cannot establish a unique converted passage."""


def _cell(value: str) -> str:
    # Markdown postprocessing can add a space before a standalone script.
    # Preserve every letter, delimiter, operator and script direction.
    return re.sub(r"\s+(?=\$\{\}[_^]\{[+−\w-]{1,6}\}\$)", "", " ".join(value.split()))


class TableLayout:
    """Re-create only full cells, using the converter's physical script rules."""

    def __init__(self) -> None:
        self.lines: list[tuple[str, int, int]] = []

    def record(self, spans: list[dict], values: list[str], start: int) -> None:
        from .converter.pdf_numeric_spans import line_text

        runs = [dict(s, text=v) for s, v in zip(spans, values)]
        # NFKC expands the isolated TeX tilde to a space and combining mark.
        # Reconstruct only a single proven overprint, never a nearby operator.
        # Keep offsets in the original folded stream for the actual boxes.
        if values.count(" \u0303") == 1:
            from .converter.table_source_lines import _overmarks

            mark = runs[values.index(" \u0303")]
            if ([c["c"] for c in mark.get("chars", ())] == ["˜"]
                    and all(run.get("origin") for run in runs)):
                mark["text"] = "˜"
            value = _cell(_overmarks(line_text(runs, table=True), runs))
        else:
            value = _cell(line_text(runs, table=True))
        self.lines.append((value, start, start + sum(map(len, values))))

    def ranges(self, text: str, cells: list[str]) -> Iterator[list[tuple[int, int]]]:
        expected = [_cell(c) for c in cells]
        for i, (value, _, _) in enumerate(self.lines):
            if value != expected[0]:
                continue
            row = self.lines[i:i + len(cells)]
            if [s for s, _, _ in row] != expected:
                continue
            if any(text[a[2]:b[1]].strip() for a, b in zip(row, row[1:])):
                continue
            yield [(a, b) for _, a, b in row]


def _flatten_notation(quote: str) -> tuple[str, dict[int, str], dict[int, str]]:
    powers: dict[int, str] = {}
    subscripts: dict[int, str] = {}
    removed = 0

    def flatten(match: re.Match) -> str:
        nonlocal removed
        if match[1]:
            value = "10" + match[1]
            powers[match.start() - removed] = match[1]
        elif match[2]:
            value = match[2] + match[3]
            subscripts[match.start() - removed] = match[3]
        else:
            value = match[4] + match[5]
            powers[match.start() - removed] = match[5]
        removed += len(match[0]) - len(value)
        return value

    return _NOTATION.sub(flatten, quote), powers, subscripts


def _decimal_boundary(text: str, pos: int) -> bool:
    left, right = text[pos - 1], text[pos]
    if left.isdigit() and right.isdigit():
        return True
    if left in ".," and right.isdigit():
        return pos >= 2 and text[pos - 2].isdigit()
    if right in ".," and left.isdigit():
        return text[pos + 1:pos + 2].isdigit()
    return False


class PassageLayout:
    """Offsets always refer to the original page stream, including line breaks."""

    def __init__(self) -> None:
        self.boundaries: set[int] = set()
        self.powers: dict[int, str] = {}
        self.subscripts: dict[int, str] = {}
        self.markers: dict[int, tuple[str, float]] = {}
        self.notes: dict[str, float] = {}
        self.relations: dict[int, tuple[str, str]] = {}
        self.inline: list[tuple[int, int]] = []
        self.printed = None
        self.estimates: list[tuple[int, int, str]] | None = None
        self.matches: set[tuple[int, int]] = set()
        self.operator_boxes: dict[int, tuple[float, ...]] = {}
        self.plot: tuple[int, int] | None = None

    def locate_estimates(self, text: str, phrase: str) -> None:
        """Require the complete value and condition, with or without its separate printed tag."""
        if not self.estimates:
            return
        wanted = " ".join(phrase.split())
        for start, stop, literal in self.estimates:
            raw = text[start:stop]
            a = start + len(raw) - len(raw.lstrip())
            body, _, tag = literal.rpartition(" ")
            if not raw.rstrip().endswith(tag):
                continue
            if literal == wanted:
                self.matches.add((a, start + len(raw.rstrip())))
            elif body == wanted or body.removesuffix(".").removesuffix(",") == wanted:
                value = raw.rstrip()[:-len(tag)].rstrip()
                if body != wanted:
                    if value[-1:] != body[-1:]:
                        continue
                    value = value[:-1].rstrip()
                self.matches.add((a, start + len(value)))

    def has_note(self, pos: int) -> bool:
        marker = self.markers.get(pos)
        return bool(marker and self.notes.get(marker[0], -1) > marker[1])

    def _record_notes(self, spans: list[dict], values: list[str], start: int) -> None:
        """Require both a raised callout and a matching note below it on this page."""
        if re.fullmatch(r"[1-9]\d?", values[0]) and values[1].lstrip()[:1].isalpha():
            mark, body = spans[:2]
            size = body.get("size") or 0
            if (size > 0 and 0.48 <= (mark.get("size") or 0) / size <= 0.86
                    and mark.get("origin") and body.get("origin") and mark.get("bbox") and body.get("bbox")
                    and -0.05 <= (body["bbox"][0] - mark["bbox"][2]) / size <= 0.35
                    and 0.16 <= (body["origin"][1] - mark["origin"][1]) / size <= 0.70):
                self.notes[values[0]] = max(self.notes.get(values[0], -1), mark["origin"][1] - size)
        pos = start
        for i, value in enumerate(values[:-1]):
            pos += len(value)
            if not value.endswith(".") or not values[i + 1][:1].isdigit():
                continue
            from .converter.pdf_numeric_spans import raised_note_number

            if raised_note_number(spans[i], spans[i + 1], values[i + 1]):
                self.markers[pos] = values[i + 1], spans[i + 1]["origin"][1]

    def record(self, spans: list[dict], values: list[str], start: int) -> None:
        if len(values) < 2:
            return
        self._record_notes(spans, values, start)
        if len(values) >= 7 and any(v in {"∝", "≈", "="} for v in values):
            from .converter.pdf_script_runs import prose_relation

            # Use the original symbols (in particular ℓ versus l) to verify
            # TeX, but keep offsets in the folded text used for PDF boxes.
            raw = [dict(s, text="".join(c["c"] for c in s.get("chars", [])) or v)
                   for s, v in zip(spans, values)]
            if relation := prose_relation(raw):
                offset = start + sum(map(len, values[:relation.start]))
                self.relations[offset] = relation.tex, "".join(values[relation.start:relation.end])
        from .converter.pdf_numeric_spans import assigned_powers, assigned_subscripts

        assignments = assigned_subscripts(spans, values)
        raised = assigned_powers(spans, values, assignments)
        pos = start
        for i, value in enumerate(values):
            if i in raised:
                number, exponent = raised[i]
                self.powers[pos + len(value) - len(number)] = exponent
            if i in assignments:
                self.subscripts[pos + len(value) - 1] = assignments[i][1]
            if i and value and values[i - 1]:
                left, right = spans[i - 1].get("bbox"), spans[i].get("bbox")
                size = max(spans[i - 1].get("size") or 0, spans[i].get("size") or 0)
                if left and right and size > 0:
                    gap = (right[0] - left[2]) / size
                    # A separately printed hat can sit directly over its base.
                    last = values[i - 1][-1]
                    limit = -1.0 if last in "ˆ˜¯" or unicodedata.combining(last) else -0.6
                    if limit <= gap <= 0.6:
                        self.boundaries.add(pos)
                if values[i - 1].endswith("10") and value[0] in "+−-0123456789":
                    # Reuse the converter's baseline, size and superscript checks.
                    # The source for a printed power must never be subtraction.
                    from .converter.pdf_numeric_spans import printed_power

                    runs = [dict(s, text=t) for s, t in zip(spans[i - 1:i + 7], values[i - 1:i + 7])]
                    power = printed_power(runs, 1, values[i - 1])
                    if power:
                        self.powers[pos - 2] = power[1]
            pos += len(value)

    def ranges(self, text: str, quote: str, skip: set[int]) -> Iterator[tuple[int, int]]:
        """Locate every character, then verify every gap before accepting an interval."""
        if not skip:
            yield from self.matches
        quote = quote.translate(_QUOTES)
        yield from self._ranges(text, quote, skip)
        if self.printed is not None and (projection := self.printed.project(quote)):
            yield from self._ranges(text, projection.text, skip, projection)

    def _ranges(self, text: str, quote: str, skip: set[int], projection=None) -> Iterator[tuple[int, int]]:
        required = None
        if self.relations and "($" in quote:
            # Reinstate one complete printed run, then require its geometry
            # at the matched offset. The same formula elsewhere cannot prove it.
            for tex, physical in self.relations.values():
                token = "(" + tex + ")"
                if token in quote:
                    prefix, _, suffix = quote.partition(token)
                    required = len(_flatten_notation(prefix)[0]) + 1, (tex, physical)
                    quote = prefix + "(" + physical + ")" + suffix
                    break
        phrase, wanted, subscripts = _flatten_notation(quote)
        if (wanted and not self.powers) or (subscripts and not self.subscripts):
            return
        # The converter can rejoin one word and leave another split. Remove
        # a quoted wrap only if its physical counterpart is checked below.
        kept = {m.start() for m in _KEPT_WRAP.finditer(phrase)} if skip else set()
        indices = [i for i, c in enumerate(phrase) if not c.isspace() and i not in kept]
        if required:
            at, relation = required
            if at not in indices:
                return
            relation_start = indices.index(at)
        needle = "".join(phrase[i] for i in indices)
        if len(needle) < _MIN_LAYOUT_CHARACTERS:
            return
        source = text.translate(_QUOTES)
        if wanted:
            chars = list(source)
            for i, power in self.powers.items():
                if power.startswith("-") and chars[i + 2] == "−":
                    chars[i + 2] = "-"
            source = "".join(chars)
        offsets = [i for i, c in enumerate(source) if not c.isspace() and i not in skip]
        compact = "".join(source[i] for i in offsets)
        cursor = comparisons = 0
        while (pos := compact.find(needle, cursor)) >= 0:
            comparisons += len(needle)
            if comparisons > _MAX_COMPARISONS:
                raise TooManyLayoutMatches
            cursor = pos + 1
            stop = pos + len(needle)
            if required and self.relations.get(offsets[pos + relation_start]) != relation:
                continue
            if projection and any(
                self.printed.tokens.get(offsets[pos + j]) != projection.required[i]
                for j, i in enumerate(indices) if i in projection.required
            ):
                continue
            if (wanted or self.powers) and any(
                self.powers.get(offsets[pos + j]) != wanted.get(i) for j, i in enumerate(indices)
            ):
                continue
            # Legacy plain-text excerpts remain locatable. Explicit TeX
            # assignments require the complete printed subscript, including
            # any index after a comma, at the same position.
            if subscripts and any(
                self.subscripts.get(offsets[pos + j]) != subscripts.get(i) for j, i in enumerate(indices)
            ):
                continue
            for j in range(1, len(indices)):
                a, b = offsets[pos + j - 1], offsets[pos + j]
                u, v = indices[j - 1], indices[j]
                if projection and v in projection.internal:
                    # The printed run has already proved the exact glyphs,
                    # including stacked scripts on two extraction lines.
                    continue
                wrapped = a + 1 in skip
                if u + 1 in kept:
                    if not wrapped:
                        break
                elif v == u + 1:
                    printed_hyphen = b == a + 2 and WORD_WRAP.match(text, a)
                    if b != a + 1 and not wrapped and not printed_hyphen:
                        break
                    if b in self.markers and text[a - 1:a].isdigit():
                        break
                elif projection and v in projection.required and b in self.printed.unit_gaps and b == a + 1:
                    # One span may contain both the magnitude and a unit.
                    # Only the verified raised unit permits this word space.
                    continue
                elif wrapped or (b == a + 1 and (
                    b not in self.boundaries or (_decimal_boundary(text, b) and not self.has_note(b))
                )):
                    break
            else:
                yield offsets[pos], offsets[stop - 1] + 1
