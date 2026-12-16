from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Iterable

from .caption_mentions import narrative_mention
from .source_blocks import build_source_blocks, doc_id_for_path, normalize_inline_markdown


_TABLE_SEPARATOR_RE = re.compile(r"^:?-{3,}:?$")
_CELL_BREAK_RE = re.compile(r"\s*<br\s*/?>\s*|\r?\n", flags=re.I)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?%?")
_METRIC_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:LPIPS|PSNR|SSIM|RMSE|NMSE|MSE|MAE|SNR|FID|"
    r"mAP(?:@[.\d:]+)?|AP(?:50|75)?|F1|AUC|IoU|Dice|Accuracy|Precision|Recall|"
    r"FPS|FLOPs|Params?|Latency|Time)(?![A-Za-z0-9])",
    flags=re.I,
)
_DIRECTION_WORDS = {"↑": "higher is better", "↓": "lower is better"}


_IDENTIFIER_HEADER_RE = re.compile(r"(?:id|index|no\.?|number|rank)", flags=re.I)

_WITH_WITHOUT_HEADER_RE = re.compile(r"^(?:w\s*/(?:\s*o)?|with(?:out)?)$", flags=re.I)


def _clean_cell(value: Any) -> str:
    text = html.unescape(str(value or "")).replace("\u00a0", " ")
    text = text.replace(r"\|", "|")
    return normalize_inline_markdown(text).strip()


def _cell_segments(value: Any) -> list[str]:
    segments = [_clean_cell(part) for part in _CELL_BREAK_RE.split(str(value or ""))]
    return [segment for segment in segments if segment]


def _split_markdown_row(line: str) -> list[str]:
    source = str(line or "").strip()
    if source.startswith("|"):
        source = source[1:]
    if source.endswith("|") and not source.endswith(r"\|"):
        source = source[:-1]

    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    code_ticks = 0
    idx = 0
    while idx < len(source):
        char = source[idx]
        if escaped:
            buf.append(char)
            escaped = False
            idx += 1
            continue
        if char == "\\":
            buf.append(char)
            escaped = True
            idx += 1
            continue
        if char == "`":
            run = 1
            while idx + run < len(source) and source[idx + run] == "`":
                run += 1
            if code_ticks == 0:
                code_ticks = run
            elif code_ticks == run:
                code_ticks = 0
            buf.extend("`" * run)
            idx += run
            continue
        if char == "|" and code_ticks == 0:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(char)
        idx += 1
    cells.append("".join(buf).strip())
    return cells


def _is_separator_row(cells: Iterable[str]) -> bool:
    rows = [str(cell or "").replace(" ", "") for cell in cells]
    return bool(rows) and all(bool(_TABLE_SEPARATOR_RE.fullmatch(cell)) for cell in rows)


def _expand_logical_rows(cells: list[str]) -> list[list[str]]:
    segmented = [_cell_segments(cell) for cell in cells]
    segment_count = max((len(parts) for parts in segmented), default=0)
    if segment_count <= 1:
        return [[parts[0] if parts else "" for parts in segmented]]

    first_count = len(segmented[0]) if segmented else 0
    parallel_data_cells = sum(1 for parts in segmented[1:] if len(parts) == segment_count)
    can_expand = first_count == segment_count and parallel_data_cells >= 1
    if not can_expand:
        return [[" / ".join(parts) for parts in segmented]]

    out: list[list[str]] = []
    for logical_index in range(segment_count):
        row: list[str] = []
        for parts in segmented:
            if len(parts) == segment_count:
                row.append(parts[logical_index])
            elif len(parts) == 1:
                row.append(parts[0])
            else:
                row.append(" / ".join(parts))
        out.append(row)
    return out


def _header_continuation_score(cells: list[str], next_cells: list[str]) -> int:
    cleaned = [" ".join(_cell_segments(cell)).strip() for cell in cells]
    if not cleaned or cleaned[0] or sum(1 for value in cleaned if value) < 2:
        return 0
    surface = " ".join(cleaned)
    percentage_count = len(re.findall(r"(?<!\d)\d+(?:\.\d+)?%", surface))
    metric_count = len(list(_METRIC_RE.finditer(surface)))
    qualifiers = [
        value
        for value in cleaned[1:]
        if value and _WITH_WITHOUT_HEADER_RE.fullmatch(value)
    ]
    qualifier_kinds = {
        "without" if re.fullmatch(r"(?:w\s*/\s*o|without)", value, flags=re.I) else "with"
        for value in qualifiers
    }
    paired_with_without_header = len(qualifiers) >= 2 and qualifier_kinds == {"with", "without"}
    if percentage_count < 2 and metric_count < 2 and not paired_with_without_header:
        return 0
    next_cleaned = [" ".join(_cell_segments(cell)).strip() for cell in next_cells]
    if not next_cleaned or not any(next_cleaned):
        return 0
    next_numeric_count = len(list(_NUMBER_RE.finditer(" ".join(next_cleaned))))
    return percentage_count + metric_count + len(qualifiers) + (1 if next_numeric_count >= 2 else 0)


def _combine_header_rows(headers: list[str], continuation: list[str]) -> list[str]:
    width = max(len(headers), len(continuation))
    main = list(headers) + [""] * max(0, width - len(headers))
    sub = list(continuation) + [""] * max(0, width - len(continuation))

    propagated: list[str] = []
    active = ""
    for value in main:
        if value:
            active = value
        propagated.append(active)

    ratio_group = next(
        (value for value in main if re.search(r"(?:sampling\s+ratio|\bCS\s+ratio\b|\bSR\b|ratio)", value, flags=re.I)),
        "",
    )
    percent_header = sum(1 for value in sub if re.fullmatch(r"\d+(?:\.\d+)?%", value)) >= 2
    # PDF table extractors commonly flatten a spanning header into a compact
    # sequence.  For example, a table whose visual columns are
    # ``CS Ratio (7 columns) | Time | FPS`` may be emitted as
    # ``CS Ratio | Time | FPS | ...`` while the continuation row still places
    # the seven percentages in their physical columns.  Preserve the semantic
    # trailing headers by moving the compact labels to the empty continuation
    # columns after the percentage group.
    trailing_parent_by_index: dict[int, str] = {}
    if percent_header and ratio_group:
        ratio_index = next((idx for idx, value in enumerate(main) if value == ratio_group), -1)
        percent_indexes = [
            idx for idx, value in enumerate(sub) if re.fullmatch(r"\d+(?:\.\d+)?%", value)
        ]
        trailing_indexes = [
            idx
            for idx in range((max(percent_indexes) + 1) if percent_indexes else width, width)
            if not sub[idx]
        ]
        compact_trailing = [value for value in main[ratio_index + 1 :] if value]
        if ratio_index >= 0 and compact_trailing and len(compact_trailing) <= len(trailing_indexes):
            trailing_parent_by_index = dict(zip(trailing_indexes, compact_trailing))
    out: list[str] = []
    for idx in range(width):
        parent = main[idx]
        child = sub[idx]
        if child:
            if percent_header and re.fullmatch(r"\d+(?:\.\d+)?%", child) and ratio_group:
                out.append(f"{ratio_group} {child}".strip())
            else:
                out.append(" ".join(part for part in (parent or propagated[idx], child) if part).strip())
        else:
            out.append(trailing_parent_by_index.get(idx, parent))
    return out


def parse_markdown_table(raw_table: str) -> tuple[list[str], list[list[str]]]:
    lines = [line.strip() for line in str(raw_table or "").splitlines() if line.strip()]
    parsed = [_split_markdown_row(line) for line in lines]
    if len(parsed) < 2 or not _is_separator_row(parsed[1]):
        return [], []

    width = max(len(row) for row in parsed)
    headers = [" ".join(_cell_segments(cell)).strip() for cell in parsed[0]]
    headers.extend([""] * max(0, width - len(headers)))
    data_start = 2
    if len(parsed) >= 4 and _header_continuation_score(parsed[2], parsed[3]) > 0:
        continuation = [" ".join(_cell_segments(cell)).strip() for cell in parsed[2]]
        headers = _combine_header_rows(headers[:width], continuation)
        data_start = 3

    rows: list[list[str]] = []
    for raw_row in parsed[data_start:]:
        padded = list(raw_row) + [""] * max(0, width - len(raw_row))
        for logical_row in _expand_logical_rows(padded[:width]):
            if any(str(value or "").strip() for value in logical_row):
                rows.append(logical_row)
    return headers[:width], rows


def _metric_specs(header: str) -> list[dict[str, str]]:
    text = str(header or "").strip()
    matches = list(_METRIC_RE.finditer(text))
    if not matches:
        return []
    prefix = text[: matches[0].start()].strip(" \t:/,;-_")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for match_index, match in enumerate(matches):
        name = str(match.group(0) or "").strip()
        next_start = matches[match_index + 1].start() if match_index + 1 < len(matches) else len(text)
        suffix = text[match.end() : next_start]
        direction = next((symbol for symbol in ("↑", "↓") if symbol in suffix), "")
        qualifier_surface = suffix.replace("↑", " ").replace("↓", " ").strip(" \t:,;-_()[]")
        qualifier = ""
        if _WITH_WITHOUT_HEADER_RE.fullmatch(qualifier_surface):
            qualifier = (
                "w/o"
                if re.fullmatch(r"(?:w\s*/\s*o|without)", qualifier_surface, flags=re.I)
                else "w/"
            )
        label = " ".join(part for part in (prefix, name, direction, qualifier) if part).strip()
        key = label.lower()
        if not label or key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "label": label, "direction": direction})
    return out


def _metric_facts(header: str, value: str) -> list[dict[str, str]]:
    specs = _metric_specs(header)
    numbers = [str(match.group(0) or "").strip() for match in _NUMBER_RE.finditer(str(value or ""))]
    if not specs or len(specs) != len(numbers):
        return []
    return [
        {
            "metric": spec["name"],
            "label": spec["label"],
            "value": number,
            "direction": spec["direction"],
        }
        for spec, number in zip(specs, numbers)
    ]


def _metric_label_search_surface(label: str) -> str:
    surface = str(label or "").strip()
    if re.search(r"w\s*/\s*o\s*$", surface, flags=re.I):
        return f"{surface} (without)"
    if re.search(r"w\s*/\s*$", surface, flags=re.I):
        return f"{surface} (with)"
    return surface


def _metric_discriminator_column(headers: list[str], rows: list[list[str]]) -> int | None:
    for index, header in enumerate(headers[1:5], start=1):
        if not re.fullmatch(r"(?:index|metric|metrics|measure|measurement|criterion)", str(header or "").strip(), flags=re.I):
            continue
        values = [str(row[index] if index < len(row) else "").strip() for row in rows]
        values = [value for value in values if value]
        metric_values = sum(1 for value in values if _metric_specs(value))
        if len(values) >= 2 and metric_values >= max(2, int(len(values) * 0.6)):
            return index
    return None


def _label_column_count(headers: list[str], rows: list[list[str]] | None = None) -> int:
    discriminator = _metric_discriminator_column(headers, rows or [])
    if discriminator is not None:
        return discriminator + 1
    # With an empty corner, a later recognized metric must not turn an
    # earlier, already numeric measurement into part of the row identity.
    if (len(headers) >= 3 and not headers[0] and all(headers[1:]) and rows and len(rows) >= 2
            and all(len(row) == len(headers) and row[0] and re.search(r"[^\W\d_]", row[0])
                    and re.fullmatch(r"[+−-]?\d+(?:[.,]\d+)?%?", row[1]) for row in rows)):
        return 1
    for index, header in enumerate(headers):
        if index <= 0:
            continue
        if _metric_specs(header):
            return index
        if re.search(r"\b(?:sampling\s+ratio|CS\s+ratio|SR)\b.*\d+(?:\.\d+)?%", header, flags=re.I):
            return index
        if re.search(r"\d+(?:\.\d+)?%", header):
            return index
    return 1


def _table_location_prefix(table: dict[str, Any]) -> str:
    number = int(table.get("table_number") or 0)
    # `table_index` is only the parser's ordinal.  It must never be presented as
    # an authored table number: converted papers can contain an uncaptioned or
    # duplicated table between Table 5 and Table 6, and calling that duplicate
    # "Table 6" makes the retrieved evidence factually misleading.
    label = f"Table {number}" if number > 0 else "Table data"
    heading = str(table.get("heading_path") or "").strip()
    caption = str(table.get("caption") or "").strip()
    parts = [label.rstrip(" .")]
    if heading:
        parts.append(heading.rstrip(" ."))
    if caption and caption.lower() not in {heading.lower(), label.lower()}:
        parts.append(caption.rstrip(" ."))
    return ". ".join(parts)


def table_value_text(text: str, meta: dict[str, Any]) -> str:
    """Score the row or metric values without the repeated search-only prefix."""
    if meta.get("structured_kind") not in ("table_row", "table_metric"):
        return text
    number = str(meta.get("table_number") or 0)
    if not re.fullmatch(r"\d{1,9}", number):
        return text
    prefix = _table_location_prefix({
        "table_number": int(number), "heading_path": meta.get("heading_path"), "caption": meta.get("table_caption"),
    })
    return text.removeprefix(prefix + ". ")


def _table_metric_context(table: dict[str, Any]) -> str:
    caption = re.sub(r"\[[^\]]+\]", " ", str(table.get("caption") or ""))
    caption = re.sub(r"\s+", " ", caption).strip(" .:;,-")
    patterns = (
        r"\bresults?\s+(?:on|for)\s+([A-Za-z0-9][A-Za-z0-9+_.-]*)",
        r"\b(?:on|for)\s+([A-Za-z0-9][A-Za-z0-9+_.-]*)\s+(?:dataset|benchmark)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, caption, flags=re.I)
        if match:
            return str(match.group(1) or "").strip()
    return ""


def _contextual_metric_label(table: dict[str, Any], label: str) -> str:
    metric_label = str(label or "").strip()
    context = _table_metric_context(table)
    if not context or context.lower() in metric_label.lower():
        return metric_label
    return f"{context} {metric_label}".strip()


def _table_subject_kind(label: str) -> str:
    surface = str(label or "").strip()
    if re.search(
        r"\b(?:blocks?|layers?|depth|width|variant|setting|configuration|component|activation|sigma|"
        r"sampling\s+ratio|CS\s+ratio|SR|patch(?:es)?)\b|"
        r"块数|层数|深度|宽度|变体|设置|配置|组件|激活|采样率",
        surface,
        flags=re.I,
    ):
        return "variant"
    if re.search(r"\b(?:method|model|network|algorithm|architecture)\b|方法|模型|网络|算法|架构", surface, flags=re.I):
        return "method"
    return ""


def _parse_valid_table_block(block: dict[str, Any]) -> tuple[list[str], list[list[str]]] | None:
    from .converter.tables import markdown_table_block_has_ambiguous_breaks, markdown_table_block_is_fragmented

    raw_table = str(block.get("raw_text") or "")
    if markdown_table_block_is_fragmented(raw_table) or markdown_table_block_has_ambiguous_breaks(raw_table):
        return None
    headers, raw_rows = parse_markdown_table(raw_table)
    if not headers or not raw_rows:
        return None
    return headers, raw_rows


def _build_table_record_from_parsed(
    block: dict[str, Any],
    *,
    headers: list[str],
    raw_rows: list[list[str]],
    table_index: int,
) -> dict[str, Any]:
    number = int(block.get("number") or block.get("table_number") or 0)
    table: dict[str, Any] = {
        "table_index": int(table_index),
        "table_number": number,
        "caption": str(block.get("caption_text") or "").strip(),
        "heading_path": str(block.get("heading_path") or "").strip(),
        "block_id": str(block.get("block_id") or "").strip(),
        "anchor_id": str(block.get("anchor_id") or "").strip(),
        "line_start": int(block.get("line_start") or 0),
        "line_end": int(block.get("line_end") or 0),
        "headers": headers,
        "rows": [],
    }
    page_start = int(block.get("page_start") or 0)
    page_end = int(block.get("page_end") or page_start or 0)
    if page_start > 0:
        table["page_start"] = page_start
        table["page_end"] = page_end or page_start

    metric_discriminator = _metric_discriminator_column(headers, raw_rows)
    label_column_count = min(max(1, _label_column_count(headers, raw_rows)), max(1, len(headers) - 1))
    row_headers = [
        (
            "Metric"
            if index == metric_discriminator and str(headers[index] or "").strip().lower() == "index"
            else (headers[index] or f"Row field {index + 1}")
        )
        for index in range(label_column_count)
    ]
    row_header = " / ".join(row_headers)
    row_subject_kind = _table_subject_kind(row_header)
    carried_labels = [""] * label_column_count
    metric_series: dict[str, dict[str, Any]] = {}
    for row_index, values in enumerate(raw_rows, start=1):
        label_parts: list[str] = []
        for label_index in range(label_column_count):
            value = str(values[label_index] if label_index < len(values) else "").strip()
            if value:
                carried_labels[label_index] = value
            effective = value or carried_labels[label_index]
            if effective:
                label_parts.append(effective)
        label = " / ".join(label_parts) or f"Row {row_index}"
        transposed_specs = _metric_specs(label) if label_column_count == 1 else []
        transposed_metric_row = bool(transposed_specs) and sum(
            1 for value in values[label_column_count:] if str(value or "").strip()
        ) >= 2
        cells: list[dict[str, Any]] = []
        fact_texts: list[str] = []
        for column_index in range(label_column_count, max(len(headers), len(values))):
            header = str(headers[column_index] if column_index < len(headers) else "").strip() or f"Column {column_index + 1}"
            value = str(values[column_index] if column_index < len(values) else "").strip()
            if not value:
                continue
            facts = _metric_facts(label if transposed_metric_row else header, value)
            cell: dict[str, Any] = {"column_index": column_index, "column": header, "value": value}
            if facts:
                cell_facts: list[dict[str, str]] = []
                for fact in facts:
                    fact_label = (
                        _contextual_metric_label(table, fact["label"])
                        if transposed_metric_row
                        else fact["label"]
                    )
                    cell_fact = {**fact, "label": fact_label}
                    cell_facts.append(cell_fact)
                    if transposed_metric_row:
                        fact_texts.append(
                            f"{header} {_metric_label_search_surface(fact_label)} = {fact['value']}"
                        )
                    else:
                        fact_texts.append(f"{_metric_label_search_surface(fact_label)} = {fact['value']}")
                    series = metric_series.setdefault(
                        fact_label,
                        {
                            "label": fact_label,
                            "metric": fact["metric"],
                            "direction": fact["direction"],
                            "subject_label": headers[0] if transposed_metric_row else row_header,
                            "subject_kind": (
                                _table_subject_kind(headers[0])
                                if transposed_metric_row
                                else row_subject_kind
                            ),
                            "values": [],
                        },
                    )
                    series["values"].append(
                        {
                            "row_label": header if transposed_metric_row else label,
                            "value": fact["value"],
                        }
                    )
                cell["metrics"] = cell_facts
            else:
                fact_texts.append(f"{header} = {value}")
                if _NUMBER_RE.search(value) and not _IDENTIFIER_HEADER_RE.fullmatch(header):
                    series = metric_series.setdefault(
                        header,
                        {
                            "label": header,
                            "metric": header,
                            "direction": "",
                            "subject_label": row_header,
                            "subject_kind": row_subject_kind,
                            "values": [],
                        },
                    )
                    series["values"].append({"row_label": label, "value": value})
            cells.append(cell)

        prefix = _table_location_prefix(table)
        facts_surface = "; ".join(fact_texts)
        search_text = f"{prefix}. {row_header}: {label}. {facts_surface}".strip()
        table["rows"].append(
            {
                "row_index": row_index,
                "row_label": label,
                "cells": cells,
                "search_text": search_text[:6000],
                "locate_anchor": f"{row_header}: {label}",
            }
        )

    table["row_count"] = len(table["rows"])
    table["metric_series"] = list(metric_series.values())
    return table


def _build_table_record(block: dict[str, Any], *, table_index: int) -> dict[str, Any] | None:
    parsed = _parse_valid_table_block(block)
    if parsed is None:
        return None
    headers, raw_rows = parsed
    return _build_table_record_from_parsed(
        block,
        headers=headers,
        raw_rows=raw_rows,
        table_index=table_index,
    )


_ADJACENT_TABLE_CAPTION_RE = re.compile(
    r"^\s*\*{0,2}\s*(?:table|tab\.?|表)\s*(?:s?(\d+)|[ivx]+)\b[:.\s\-—]*",
    flags=re.I,
)
_CONTINUED_CAPTION_RE = re.compile(
    r"(?i)\b(?:table|tab\.?|表)\s*(?:s?\d+|[ivx]+)?\b.*(?:\bcontinued\b|\bcont\.?\b|（续）|\(续\))"
)
_PURE_NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:%|e[+-]?\d+)?$", flags=re.I)


def _is_continued_table_caption_text(text: str) -> bool:
    clean = normalize_inline_markdown(str(text or "")).strip()
    return bool(clean and len(clean) <= 320 and _CONTINUED_CAPTION_RE.search(clean))


def _row_looks_like_headless_data(candidate_header: list[str], parent_headers: list[str]) -> bool:
    if len(candidate_header) != len(parent_headers) or len(parent_headers) < 2:
        return False
    parent_has_text = any(
        bool(str(h or "").strip()) and not _PURE_NUMERIC_CELL_RE.match(str(h or "").strip())
        for h in parent_headers[1:]
    )
    if not parent_has_text:
        return False
    cand_num = sum(1 for c in candidate_header[1:] if _PURE_NUMERIC_CELL_RE.match(str(c or "").strip()))
    return cand_num >= max(1, (len(parent_headers) - 1 + 1) // 2)


def _infer_adjacent_table_caption(blocks: list[dict[str, Any]], idx: int) -> tuple[str, int]:
    """Check immediately preceding or following prose block for a Table N caption when unattached."""
    cur_page = int(blocks[idx].get("page_start") or 0)
    for neighbor_idx in (idx - 1, idx + 1):
        if neighbor_idx < 0 or neighbor_idx >= len(blocks):
            continue
        nb = blocks[neighbor_idx]
        if not isinstance(nb, dict):
            continue
        if str(nb.get("kind") or "").strip().lower() not in {"paragraph", "caption", "text"}:
            continue
        nb_page = int(nb.get("page_start") or 0)
        if cur_page > 0 and nb_page > 0 and nb_page != cur_page:
            continue
        txt = normalize_inline_markdown(str(nb.get("raw_text") or nb.get("text") or "")).strip()
        if not txt or len(txt) > 420:
            continue
        if (label := _ADJACENT_TABLE_CAPTION_RE.match(txt)) and not narrative_mention(txt):
            # A Roman caption may cite another table. Only the leading
            # label can supply this table's numeric ID.
            return txt, int(label.group(1) or 0)
    return "", 0


def build_table_index_payload(
    md_path: Path | str,
    blocks: list[dict[str, Any]],
    *,
    version: int,
) -> dict[str, Any]:
    path = Path(str(md_path or "")).expanduser()
    staged: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks):
        if not isinstance(block, dict) or str(block.get("kind") or "").strip().lower() != "table":
            continue
        eff_block = dict(block)
        if not str(eff_block.get("caption_text") or "").strip():
            inferred_cap, inferred_num = _infer_adjacent_table_caption(blocks, idx)
            if inferred_cap:
                eff_block["caption_text"] = inferred_cap
                if inferred_num > 0 and not int(eff_block.get("number") or eff_block.get("table_number") or 0):
                    eff_block["table_number"] = inferred_num
        parsed = _parse_valid_table_block(eff_block)
        if parsed is None:
            continue
        cur_headers, cur_rows = parsed

        if staged:
            prev = staged[-1]
            prev_idx = int(prev["last_block_idx"])
            gap_blocks = [b for b in blocks[prev_idx + 1 : idx] if isinstance(b, dict)]
            gap_ok = all(
                _is_continued_table_caption_text(str(b.get("raw_text") or b.get("text") or ""))
                for b in gap_blocks
            )
            prev_p_end = int(prev["block"].get("page_end") or prev["block"].get("page_start") or 0)
            cur_p_start = int(eff_block.get("page_start") or 0)
            cur_p_end = int(eff_block.get("page_end") or cur_p_start or 0)
            cur_cap = str(eff_block.get("caption_text") or "").strip()
            cur_is_cont_cap = _is_continued_table_caption_text(cur_cap) or any(
                _is_continued_table_caption_text(str(b.get("raw_text") or b.get("text") or ""))
                for b in gap_blocks
            )
            crosses_page = bool(prev_p_end > 0 and cur_p_start == prev_p_end + 1)
            cur_num = int(eff_block.get("number") or eff_block.get("table_number") or 0)
            prev_num = int(prev["block"].get("number") or prev["block"].get("table_number") or 0)
            starts_new_distinct_table = bool(
                (cur_cap and not cur_is_cont_cap)
                or (cur_num > 0 and prev_num > 0 and cur_num != prev_num)
            )
            if gap_ok and (crosses_page or cur_is_cont_cap) and not starts_new_distinct_table:
                prev_headers: list[str] = prev["headers"]
                same_headers = [h.strip().lower() for h in cur_headers] == [h.strip().lower() for h in prev_headers]
                headless_data = (not same_headers) and _row_looks_like_headless_data(cur_headers, prev_headers)
                if same_headers or headless_data:
                    if headless_data:
                        prev["rows"].append(cur_headers)
                    prev["rows"].extend(cur_rows)
                    prev["last_block_idx"] = idx
                    if cur_p_end > prev_p_end:
                        prev["block"]["page_end"] = cur_p_end
                    cur_line_end = int(eff_block.get("line_end") or 0)
                    if cur_line_end > int(prev["block"].get("line_end") or 0):
                        prev["block"]["line_end"] = cur_line_end
                    if prev_num <= 0 and cur_num > 0:
                        prev["block"]["table_number"] = cur_num
                    continue

        staged.append(
            {
                "block": eff_block,
                "headers": cur_headers,
                "rows": list(cur_rows),
                "last_block_idx": idx,
            }
        )

    tables: list[dict[str, Any]] = [
        _build_table_record_from_parsed(
            entry["block"],
            headers=entry["headers"],
            raw_rows=entry["rows"],
            table_index=t_idx,
        )
        for t_idx, entry in enumerate(staged, start=1)
    ]
    return {
        "version": int(version),
        "doc_id": doc_id_for_path(path),
        "doc_path": str(path.resolve(strict=False)),
        "table_count": len(tables),
        "row_count": sum(int(table.get("row_count") or 0) for table in tables),
        "tables": tables,
    }


def table_index_to_chunks(payload: dict[str, Any], *, source_path: str, schema_version: int) -> list[dict]:
    chunks: list[dict] = []
    for table in list(payload.get("tables") or []):
        if not isinstance(table, dict):
            continue
        clean_headers = [str(h or "").strip() for h in list(table.get("headers") or [])]
        base_meta: dict[str, Any] = {
            "source_path": source_path,
            "heading_path": str(table.get("heading_path") or "").strip(),
            "table_index": int(table.get("table_index") or 0),
            "table_number": int(table.get("table_number") or 0),
            "table_caption": str(table.get("caption") or "").strip(),
            "table_headers": clean_headers,
            "block_id": str(table.get("block_id") or "").strip(),
            "table_block_id": str(table.get("block_id") or "").strip(),
            "anchor_id": str(table.get("anchor_id") or "").strip(),
            "line_start": int(table.get("line_start") or 0),
            "line_end": int(table.get("line_end") or 0),
            "chunk_schema_version": int(schema_version),
        }
        if int(table.get("page_start") or 0) > 0:
            base_meta["page_start"] = int(table.get("page_start") or 0)
            base_meta["page_end"] = int(table.get("page_end") or table.get("page_start") or 0)

        for row in list(table.get("rows") or []):
            if not isinstance(row, dict):
                continue
            text = str(row.get("search_text") or "").strip()
            if not text:
                continue
            meta = {
                **base_meta,
                "structured_kind": "table_row",
                "table_row_index": int(row.get("row_index") or 0),
                "table_row_label": str(row.get("row_label") or "").strip(),
                "table_locate_anchor": str(row.get("locate_anchor") or "").strip(),
                "char_len": len(text),
            }
            chunks.append({"text": text, "meta": meta})

        prefix = _table_location_prefix(table)
        for series in list(table.get("metric_series") or []):
            if not isinstance(series, dict):
                continue
            label = str(series.get("label") or "").strip()
            values = [
                f"{str(item.get('row_label') or '').strip()} = {str(item.get('value') or '').strip()}"
                for item in list(series.get("values") or [])
                if isinstance(item, dict) and str(item.get("row_label") or "").strip() and str(item.get("value") or "").strip()
            ]
            if not label or not values:
                continue
            direction = _DIRECTION_WORDS.get(str(series.get("direction") or ""), "")
            direction_text = f" ({direction})" if direction else ""
            search_label = _metric_label_search_surface(label)
            text = f"{prefix}. {search_label}{direction_text}: {'; '.join(values)}"[:6000]
            meta = {
                **base_meta,
                "structured_kind": "table_metric",
                "table_metric": str(series.get("metric") or label).strip(),
                "table_metric_label": label,
                "table_metric_direction": str(series.get("direction") or ""),
                "table_subject_label": str(series.get("subject_label") or "").strip(),
                "table_subject_kind": str(series.get("subject_kind") or "").strip(),
                "char_len": len(text),
            }
            chunks.append({"text": text, "meta": meta})
    return chunks


def table_chunks_from_markdown(md_text: str, *, source_path: str, schema_version: int) -> list[dict]:
    source = str(md_text or "")
    if not re.search(r"(?m)^\s*\|.*\|\s*$", source):
        return []
    blocks = build_source_blocks(
        source,
        doc_id=doc_id_for_path(source_path),
    )
    payload = build_table_index_payload(source_path, blocks, version=schema_version)
    return table_index_to_chunks(payload, source_path=source_path, schema_version=schema_version)
