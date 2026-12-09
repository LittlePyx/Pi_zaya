from __future__ import annotations
from kb.render_computation_cache import memoize_render_computation, quote_binding_inputs
import json
import os
import re
import uuid
from collections.abc import Iterable
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path

from kb.provenance_similarity import provenance_similarity
from kb.paper_guide_contracts import _normalize_paper_guide_support_resolution
from kb.paper_guide_structured_index_runtime import (
    extract_figure_scope_from_text,
    filter_figure_index_rows,
    load_paper_guide_anchor_index,
    load_paper_guide_equation_index,
    load_paper_guide_figure_index,
    normalize_figure_scope,
)
from kb.paper_guide_shared import (
    DeepSeekChat,
    _CLAIM_EXPERIMENT_HINT_RE,
    _CLAIM_METHOD_HINT_RE,
    _CJK_WORD_RE,
    _CONTRIBUTION_BLOCK_HINT_RE,
    _CONTRIBUTION_LEADIN_HINT_RE,
    _CRITICAL_FACT_HINT_RE,
    _DEFINITION_LIKE_BLOCK_HINT_RE,
    _DISPLAY_EQ_SEG_RE,
    _EQUATION_EXPLANATION_HINT_RE,
    _EQUATION_EXPLANATION_PREFIX_RE,
    _EQ_ENV_SEG_RE,
    _EXPERIMENT_HEADING_HINTS,
    _FIGURE_CLAIM_RE,
    _FIG_NUMBER_PATTERNS,
    _FORMULA_CMD_RE,
    _FORMULA_TOKEN_RE,
    _GENERIC_HEADING_HINTS,
    _LATIN_WORD_RE,
    _METHOD_HEADING_HINTS,
    _NON_SOURCE_SEGMENT_HINTS,
    _QUOTE_ELLIPSIS_RE,
    _QUOTE_HEADING_LIKE_RE,
    _QUOTE_PATTERNS,
    _RESULT_BLOCK_HINT_RE,
    _SEG_SENT_SPLIT_RE,
    _SHELL_ONLY_RE,
    _SHELL_PREFIX_RE,
    _SUMMARY_NOVELTY_HINT_RE,
    _SUMMARY_RESULT_HINT_RE,
    _resolve_md_output_paths,
    extract_equation_number,
    has_equation_signal,
    load_source_blocks,
    match_source_blocks,
    normalize_inline_markdown,
    normalize_match_text,
    split_answer_segments,
)
from kb.path_safety import (
    path_is_within_roots,
    resolve_existing_file_under_roots,
    resolved_path,
    unique_resolved_roots,
)
from kb.table_index import parse_markdown_table

_PAPER_GUIDE_PROVENANCE_SCHEMA_VERSION = 4
_CITE_MARKER_RE = re.compile(r"\[\[\s*CITE\s*:\s*[A-Za-z0-9_-]{4,24}\s*:\s*\d{1,4}\s*\]\]", re.IGNORECASE)
_SUPPORT_MARKER_RE = re.compile(r"\[\[\s*SUPPORT\s*:\s*[A-Za-z0-9_-]{4,32}\s*\]\]", re.IGNORECASE)
_TABLE_METRIC_ALIASES = {
    "acc": "accuracy",
    "accuracy": "accuracy",
    "ap": "ap",
    "ap50": "ap50",
    "ap75": "ap75",
    "auc": "auc",
    "ber": "ber",
    "bleu": "bleu",
    "brisque": "brisque",
    "dice": "dice",
    "epe": "epe",
    "fid": "fid",
    "flop": "flops",
    "flops": "flops",
    "fps": "fps",
    "f1": "f1",
    "f1-score": "f1",
    "iou": "iou",
    "latency": "latency",
    "lpips": "lpips",
    "mae": "mae",
    "map": "map",
    "memory": "memory",
    "miou": "miou",
    "mse": "mse",
    "niqe": "niqe",
    "param": "params",
    "parameter": "params",
    "parameters": "params",
    "params": "params",
    "precision": "precision",
    "psnr": "psnr",
    "recall": "recall",
    "rmse": "rmse",
    "runtime": "runtime",
    "sam": "sam",
    "snr": "snr",
    "ssim": "ssim",
    "top1": "top1",
    "top-1": "top1",
    "top5": "top5",
    "top-5": "top5",
    "wer": "wer",
}
_SHORT_RESULT_NON_SUBJECT_TERMS = {
    "achieve",
    "achieved",
    "achieves",
    "attain",
    "attained",
    "attains",
    "are",
    "been",
    "being",
    "bs",
    "and",
    "best",
    "demonstrate",
    "demonstrated",
    "demonstrates",
    "deliver",
    "delivered",
    "delivers",
    "for",
    "from",
    "give",
    "gives",
    "given",
    "has",
    "have",
    "higher",
    "is",
    "lower",
    "method",
    "model",
    "network",
    "obtain",
    "obtained",
    "obtains",
    "performance",
    "perform",
    "performed",
    "performs",
    "outperform",
    "outperformed",
    "outperforming",
    "outperforms",
    "produce",
    "produced",
    "produces",
    "reach",
    "reached",
    "reaches",
    "report",
    "reported",
    "reports",
    "record",
    "recorded",
    "records",
    "result",
    "scale",
    "scene",
    "score",
    "scored",
    "scores",
    "show",
    "showed",
    "shown",
    "shows",
    "the",
    "top",
    "train",
    "trained",
    "training",
    "trains",
    "using",
    "value",
    "was",
    "were",
    "with",
    "yield",
    "yielded",
    "yields",
    "sigma",
    "quality",
    "q",
}
_TABLE_SUBJECT_QUALIFIER_TERMS = {
    "b",
    "batch",
    "bs",
    "db",
    "gmac",
    "gmacs",
    "mac",
    "macs",
    "method",
    "ms",
    "model",
    "na",
    "network",
    "quality",
    "q",
    "scale",
    "scene",
    "sec",
    "second",
    "seconds",
    "sigma",
    "size",
    "top",
}
_NUMBER_TOKEN_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _canonical_decimal_text(value: object) -> str | None:
    try:
        number = Decimal(str(value if value is not None else "").strip())
    except DecimalException:
        return None
    if not number.is_finite():
        return None
    if number.is_zero():
        return "0"
    sign, raw_digits, exponent = number.as_tuple()
    digits = list(raw_digits)
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    adjusted = exponent + len(digits) - 1
    if abs(adjusted) > 1000:
        coefficient = str(digits[0])
        if len(digits) > 1:
            coefficient += "." + "".join(str(digit) for digit in digits[1:])
        return f"{'-' if sign else ''}{coefficient}e{adjusted}"
    digit_text = "".join(str(digit) for digit in digits)
    if exponent >= 0:
        plain_text = digit_text + ("0" * exponent)
    else:
        decimal_position = len(digit_text) + exponent
        if decimal_position > 0:
            plain_text = f"{digit_text[:decimal_position]}.{digit_text[decimal_position:]}"
        else:
            plain_text = f"0.{('0' * -decimal_position)}{digit_text}"
    return f"{'-' if sign else ''}{plain_text}"


def _normalize_numeric_surface(value: object) -> str:
    text = str(value or "").translate(
        str.maketrans({"−": "-", "–": "-", "—": "-", "﹣": "-", "－": "-"})
    )
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return re.sub(r"\[\s*\d+(?:\s*(?:[,;]|-|–|—)\s*\d+)*\s*\]", " ", text)


def _table_label_terms(value: object) -> list[str]:
    normalized = normalize_match_text(_normalize_numeric_surface(value))
    token_re = re.compile(
        rf"(?<![a-z0-9_])\d+[a-z][a-z0-9_]*(?:[+\-]+[a-z0-9_+]*)?"
        rf"|(?<![a-z0-9_])[a-z][a-z0-9_]*(?:[+\-]+[a-z0-9_+]*)?"
        rf"|(?<![a-z0-9_]){_NUMBER_TOKEN_PATTERN}(?![a-z0-9_])"
    )
    terms: list[str] = []
    for match in token_re.finditer(normalized):
        token = str(match.group(0) or "").strip().lower()
        if not token:
            continue
        if re.fullmatch(_NUMBER_TOKEN_PATTERN, token):
            canonical_number = _canonical_decimal_text(token)
            if canonical_number is None:
                continue
            token = f"#{canonical_number}"
        if token not in terms:
            terms.append(token)
    return terms


def _canonical_table_metric_terms(values: Iterable[str]) -> set[str]:
    metrics = {
        _TABLE_METRIC_ALIASES[component]
        for token in values
        for component in str(token or "").split("_")
        if component in _TABLE_METRIC_ALIASES
    }
    # "Top-1 Accuracy" and "Top-5 Accuracy" are each one compound metric,
    # not ambiguous claims mentioning both a rank metric and generic accuracy.
    if metrics.intersection({"top1", "top5"}):
        metrics.discard("accuracy")
    return metrics


def _table_metric_terms(value: object) -> set[str]:
    surface = normalize_match_text(str(value or ""))
    metrics = _canonical_table_metric_terms(_table_label_terms(value))
    if re.search(r"\btop\s*[-_]?\s*1\b", surface):
        metrics.add("top1")
        metrics.discard("accuracy")
    if re.search(r"\btop\s*[-_]?\s*5\b", surface):
        metrics.add("top5")
        metrics.discard("accuracy")
    if re.search(r"\bap\s*[-_]?\s*50\b", surface):
        metrics.add("ap50")
        metrics.discard("ap")
    if re.search(r"\bap\s*[-_]?\s*75\b", surface):
        metrics.add("ap75")
        metrics.discard("ap")
    return metrics


def _table_axis_terms(value: object) -> set[str]:
    surface = _normalize_numeric_surface(value).lower()
    axes: set[str] = set()
    axis_patterns = {
        "sigma": rf"(?:\bsigma\b|σ)\s*(?:=|:)?\s*({_NUMBER_TOKEN_PATTERN})",
        "batch": (
            rf"(?:\b(?:bs|b)\b\s*(?:=|:)\s*({_NUMBER_TOKEN_PATTERN})"
            rf"|\bbatch(?:\s+size)?\b\s*(?:=|:)?\s*({_NUMBER_TOKEN_PATTERN}))"
        ),
        "scene": rf"\bscene\b\s*(?:=|:)?\s*({_NUMBER_TOKEN_PATTERN})",
        "quality": (
            rf"(?:\bq\b\s*(?:=|:)\s*({_NUMBER_TOKEN_PATTERN})"
            rf"|\bquality\b\s*(?:=|:)?\s*({_NUMBER_TOKEN_PATTERN}))"
        ),
        "scale": rf"\bscale\b\s*(?:=|:)?\s*({_NUMBER_TOKEN_PATTERN})",
    }
    for axis_name, pattern in axis_patterns.items():
        for match in re.finditer(pattern, surface):
            raw_number = next(
                (group for group in match.groups() if group is not None),
                "",
            )
            canonical_number = _canonical_decimal_text(raw_number)
            if canonical_number is None:
                continue
            axes.add(f"{axis_name}={canonical_number}")
    for match in re.finditer(rf"(?:×|\bx)\s*({_NUMBER_TOKEN_PATTERN})(?![a-z0-9_])", surface):
        canonical_number = _canonical_decimal_text(match.group(1))
        if canonical_number is None:
            continue
        axes.add(f"scale={canonical_number}")
    for metric_name in ("map", "iou", "ap"):
        for match in re.finditer(
            rf"\b{metric_name}\s*@\s*({_NUMBER_TOKEN_PATTERN})",
            surface,
        ):
            canonical_number = _canonical_decimal_text(match.group(1))
            if canonical_number is None:
                continue
            axes.add(f"{metric_name}_threshold={canonical_number}")
    return axes


def _strip_table_axis_expressions(value: object) -> str:
    surface = _normalize_numeric_surface(value)
    patterns = (
        rf"(?:\bsigma\b|σ)\s*(?:=|:)?\s*{_NUMBER_TOKEN_PATTERN}",
        rf"\b(?:bs|b)\b\s*(?:=|:)\s*{_NUMBER_TOKEN_PATTERN}",
        rf"\bbatch(?:\s+size)?\b\s*(?:=|:)?\s*{_NUMBER_TOKEN_PATTERN}",
        rf"\bscene\b\s*(?:=|:)?\s*{_NUMBER_TOKEN_PATTERN}",
        rf"\bq\b\s*(?:=|:)\s*{_NUMBER_TOKEN_PATTERN}",
        rf"\bquality\b\s*(?:=|:)?\s*{_NUMBER_TOKEN_PATTERN}",
        rf"\bscale\b\s*(?:=|:)?\s*{_NUMBER_TOKEN_PATTERN}",
        rf"(?:×|\bx)\s*{_NUMBER_TOKEN_PATTERN}(?![a-z0-9_])",
    )
    for pattern in patterns:
        surface = re.sub(pattern, " ", surface, flags=re.IGNORECASE)
    return surface


def _axis_number_terms(values: Iterable[str]) -> set[str]:
    terms: set[str] = set()
    for value in values:
        _separator, _equals, number = str(value or "").partition("=")
        if number:
            terms.add(f"#{number}")
    return terms


def _table_metric_number_terms(value: object) -> set[str]:
    surface = _normalize_numeric_surface(value).lower()
    terms: set[str] = set()
    patterns = (
        rf"\btop\s*[-_]?\s*({_NUMBER_TOKEN_PATTERN})",
        rf"\bap\s*[-_]?\s*({_NUMBER_TOKEN_PATTERN})",
        rf"\b(?:map|iou)\s*@\s*({_NUMBER_TOKEN_PATTERN})",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, surface):
            canonical_number = _canonical_decimal_text(match.group(1))
            if canonical_number is None:
                continue
            terms.add(f"#{canonical_number}")
    return terms


def _normalize_table_subject_terms(
    values: Iterable[str],
    *,
    excluded_metric_terms: Iterable[str] = (),
    excluded_number_terms: Iterable[str] = (),
) -> set[str]:
    ordered_values = list(values)
    excluded_metrics = {str(value or "").strip().lower() for value in excluded_metric_terms}
    excluded_numbers = {str(value or "").strip().lower() for value in excluded_number_terms}

    def _is_excluded_axis_token(token: str) -> bool:
        match = re.fullmatch(rf"x({_NUMBER_TOKEN_PATTERN})", token)
        if not match:
            return False
        canonical_number = _canonical_decimal_text(match.group(1))
        if canonical_number is None:
            return False
        return f"#{canonical_number}" in excluded_numbers

    terms = {
        token
        for token in ordered_values
        if _TABLE_METRIC_ALIASES.get(token, "") not in excluded_metrics
        and token not in excluded_numbers
        and not _is_excluded_axis_token(token)
        and token not in _TABLE_SUBJECT_QUALIFIER_TERMS
        and not re.fullmatch(r"e[+\-]?\d+", token)
    }
    # "Baseline ours" and "proposed NAFNet" use ours/proposed as qualifiers,
    # while standalone "Ours" and "Proposed" are valid row/column labels.
    if len(terms) > 1:
        if "ours" in terms and ordered_values.index("ours") > 0:
            terms.discard("ours")
        if "proposed" in terms:
            terms.discard("proposed")
    return terms


def _table_subject_terms(
    value: object,
    *,
    excluded_metric_terms: Iterable[str] = (),
    excluded_number_terms: Iterable[str] = (),
) -> set[str]:
    return _normalize_table_subject_terms(
        _table_label_terms(value),
        excluded_metric_terms=excluded_metric_terms,
        excluded_number_terms=excluded_number_terms,
    )


def _extract_short_result_claim(raw_segment: str) -> tuple[str, list[str]]:
    surface = re.sub(r"^\s*\d+[.)]\s+", "", _normalize_numeric_surface(raw_segment))
    trailing_condition_re = re.compile(
        rf"\s*\([^()]*?(?:\b(?:b|bs|batch(?:\s+size)?|sigma|scale|scene|quality|q)\b|σ)\s*=\s*"
        rf"{_NUMBER_TOKEN_PATTERN}[^()]*\)\s*$",
        re.IGNORECASE,
    )
    while True:
        trimmed = trailing_condition_re.sub("", surface)
        if trimmed == surface:
            break
        surface = trimmed
    surface = _strip_table_axis_expressions(surface)

    def _values_from_match(value_match: re.Match[str]) -> tuple[str, list[str]]:
        values = [str(value_match.group(1) or "").strip()]
        uncertainty = re.match(
            rf"\s*(?:±|\+/-)\s*({_NUMBER_TOKEN_PATTERN})",
            surface[value_match.end(1) :],
        )
        if uncertainty:
            values.append(str(uncertainty.group(1) or "").strip())
        return surface[: value_match.start()], values

    # Prefer an explicit result colon. Equality is considered only when no
    # colon-delimited result exists, so conditions such as sigma=25 cannot
    # displace the actual value after the colon.
    delimited_values = list(re.finditer(rf"[:：]\s*({_NUMBER_TOKEN_PATTERN})", surface))
    if delimited_values:
        return _values_from_match(delimited_values[-1])

    equality_values = [
        match
        for match in re.finditer(rf"=\s*({_NUMBER_TOKEN_PATTERN})", surface)
        if not re.search(
            r"(?:\b(?:b|bs|batch(?:\s+size)?|sigma|scale|scene|quality|q)\b|σ)\s*$",
            surface[: match.start()],
            flags=re.IGNORECASE,
        )
    ]
    if equality_values:
        return _values_from_match(equality_values[-1])

    uncertainty_values = list(
        re.finditer(
            rf"({_NUMBER_TOKEN_PATTERN})\s*(?:±|\+/-)\s*({_NUMBER_TOKEN_PATTERN})",
            surface,
        )
    )
    if uncertainty_values:
        value_match = uncertainty_values[-1]
        return surface[: value_match.start()], [
            str(value_match.group(1) or "").strip(),
            str(value_match.group(2) or "").strip(),
        ]

    all_values = [
        match
        for match in re.finditer(rf"(?<![A-Za-z0-9_]){_NUMBER_TOKEN_PATTERN}", surface)
        if not re.search(
            r"(?:\b(?:b|bs|batch(?:\s+size)?|sigma|scale|scene|quality|q)\b|σ)\s*=\s*$",
            surface[: match.start()],
            flags=re.IGNORECASE,
        )
    ]
    value_match = all_values[-1] if all_values else None
    if value_match is None:
        return surface, []
    return surface[: value_match.start()], [str(value_match.group(0) or "").strip()]


def _table_has_name_value_pair(
    raw_table: str,
    *,
    name_terms: list[str],
    numeric_terms: list[str],
    metric_terms: list[str] | None = None,
    axis_terms: list[str] | None = None,
) -> bool:
    headers, rows = parse_markdown_table(raw_table)
    if not headers or not rows or not name_terms or not numeric_terms:
        return False

    expected_names = {str(term or "").strip().lower() for term in name_terms if str(term or "").strip()}
    expected_metrics = _canonical_table_metric_terms(
        str(term or "").strip().lower()
        for term in list(metric_terms or [])
        if str(term or "").strip()
    )
    expected_axes = {
        str(term or "").strip().lower()
        for term in list(axis_terms or [])
        if str(term or "").strip()
    }
    # A multi-metric claim needs explicit metric-to-value parsing. Do not grant
    # exact evidence when the terse claim does not expose that mapping safely.
    if len(expected_metrics) > 1:
        return False

    def _values_match_names(
        values: Iterable[object],
        *,
        metric_values: Iterable[object],
        inline_value: bool = False,
    ) -> bool:
        actual_metric_terms: set[str] = set()
        raw_metric_aliases: set[str] = set()
        for value in metric_values:
            actual_metric_terms.update(_table_metric_terms(value))
            raw_metric_aliases.update(
                _TABLE_METRIC_ALIASES[component]
                for term in _table_label_terms(value)
                for component in term.split("_")
                if component in _TABLE_METRIC_ALIASES
            )
        if inline_value:
            excluded_metrics = expected_metrics or actual_metric_terms
        else:
            excluded_metrics = expected_metrics.union(actual_metric_terms, raw_metric_aliases)
        actual: set[str] = set()
        for value in values:
            excluded_numbers = _axis_number_terms(_table_axis_terms(value))
            excluded_numbers.update(_table_metric_number_terms(value))
            if inline_value:
                excluded_numbers.update(
                    f"#{canonical_number}"
                    for number in expected_numbers
                    if (canonical_number := _canonical_decimal_text(number)) is not None
                )
            actual.update(
                _table_subject_terms(
                    value,
                    excluded_metric_terms=excluded_metrics,
                    excluded_number_terms=excluded_numbers,
                )
            )
        if not actual:
            return False
        if actual == expected_names:
            return True
        # Ours/proposed can be a standalone method name or a qualifier around
        # a concrete method name ("Ours NAFNet", "proposed NAFNet").
        without_contextual = expected_names.difference({"ours", "proposed"})
        return bool(without_contextual) and actual == without_contextual

    def _number_values(value: object) -> list[Decimal]:
        out: list[Decimal] = []
        surface = _normalize_numeric_surface(value)
        for token in re.findall(rf"(?<![A-Za-z0-9_]){_NUMBER_TOKEN_PATTERN}", surface):
            try:
                out.append(Decimal(token))
            except InvalidOperation:
                continue
        return out

    try:
        expected_numbers = [Decimal(term) for term in numeric_terms]
    except InvalidOperation:
        return False

    def _has_numbers(value: object) -> bool:
        actual = _number_values(value)
        if len(expected_numbers) == 1:
            return expected_numbers[0] in actual
        width = len(expected_numbers)
        return any(actual[index : index + width] == expected_numbers for index in range(len(actual) - width + 1))

    def _axis_names(value: object) -> set[str]:
        surface = _normalize_numeric_surface(value).lower()
        names: set[str] = set()
        if re.search(r"(?:\bsigma\b|σ)", surface):
            names.add("sigma")
        if re.search(r"\b(?:batch(?:\s+size)?|bs|b)\b", surface):
            names.add("batch")
        if re.search(r"\bscene\b", surface):
            names.add("scene")
        if re.search(r"\b(?:quality|q)\b", surface):
            names.add("quality")
        if re.search(r"\bscale\b", surface):
            names.add("scale")
        return names

    def _record_axis_terms(row: list[object]) -> set[str]:
        axes: set[str] = set()
        for cell in row:
            axes.update(_table_axis_terms(cell))
        for column_index, header in enumerate(headers):
            axis_names = _axis_names(header)
            if not axis_names or _table_metric_terms(header) or column_index >= len(row):
                continue
            for number in _number_values(row[column_index]):
                normalized_number = _canonical_decimal_text(number)
                if normalized_number is None:
                    continue
                for axis_name in axis_names:
                    axes.add(f"{axis_name}={normalized_number}")
        return axes

    available_axes = _table_axis_terms(raw_table)
    for row in rows:
        available_axes.update(_record_axis_terms(list(row)))

    def _axes_by_name(values: Iterable[str]) -> dict[str, set[str]]:
        grouped: dict[str, set[str]] = {}
        for value in values:
            axis_name, separator, axis_value = str(value or "").partition("=")
            if not separator or not axis_name or not axis_value:
                continue
            grouped.setdefault(axis_name, set()).add(axis_value)
        return grouped

    available_axes_by_name = _axes_by_name(available_axes)

    def _matches_metric_axis(
        metric_values: Iterable[object],
        *,
        actual_axes: set[str],
        allow_identity_metric_aliases: bool = False,
    ) -> bool:
        actual_metrics: set[str] = set()
        for value in metric_values:
            actual_metrics.update(_table_metric_terms(value))
        if expected_metrics:
            if not expected_metrics.issubset(actual_metrics):
                return False
            extra_metrics = actual_metrics.difference(expected_metrics)
            expected_name_metrics = _canonical_table_metric_terms(expected_names)
            if extra_metrics and (
                not allow_identity_metric_aliases
                or not extra_metrics.issubset(expected_name_metrics)
            ):
                return False
        actual_axes_by_name = _axes_by_name(actual_axes)
        if expected_axes:
            expected_axes_by_name = _axes_by_name(expected_axes)
            for axis_name, expected_values in expected_axes_by_name.items():
                if axis_name not in available_axes_by_name:
                    return False
                if actual_axes_by_name.get(axis_name, set()) != expected_values:
                    return False
        # An omitted qualifier is safe only when the table exposes one value
        # for that axis. Repeated axes (for example sigma=25 and sigma=50)
        # require the answer to name which coordinate it uses.
        for axis_name, actual_values in actual_axes_by_name.items():
            if axis_name in _axes_by_name(expected_axes):
                continue
            if len(available_axes_by_name.get(axis_name, set())) > 1 and actual_values:
                return False
        return True

    identity_header_terms = {
        "algorithm",
        "algorithms",
        "approach",
        "approaches",
        "architecture",
        "architectures",
        "data",
        "dataset",
        "method",
        "methods",
        "model",
        "models",
        "name",
        "names",
        "network",
        "networks",
    }
    auxiliary_header_terms = {
        "backbone",
        "batch",
        "epoch",
        "epochs",
        "loss",
        "measure",
        "measures",
        "metric",
        "metrics",
        "optimizer",
        "quality",
        "q",
        "scale",
        "scene",
        "sigma",
    }
    has_explicit_identity_header = any(
        {
            component
            for term in _table_label_terms(header)
            for component in term.split("_")
        }.intersection(identity_header_terms)
        for header in headers
    )
    first_column_has_metric_rows = any(
        bool(row) and bool(_table_metric_terms(row[0]))
        for row in rows
    )
    later_header_has_metric = any(
        _table_metric_terms(header)
        for header in headers[1:]
    )
    allow_transposed_layout = (
        not has_explicit_identity_header
        or (first_column_has_metric_rows and not later_header_has_metric)
    )

    def _is_identity_column(column_index: int) -> bool:
        if column_index >= len(headers):
            return False
        label_terms = {
            component
            for term in _table_label_terms(headers[column_index])
            for component in term.split("_")
        }
        if label_terms.intersection(identity_header_terms):
            return True
        if label_terms.intersection(auxiliary_header_terms):
            return False
        return column_index == 0 and not _table_metric_terms(headers[column_index])

    def _row_identity_values(row: list[object], value_column: int) -> list[object]:
        values: list[object] = [headers[value_column]]
        values.extend(
            row[column_index]
            for column_index in range(min(len(headers), len(row)))
            if column_index != value_column and _is_identity_column(column_index)
        )
        return values

    def _transposed_identity_values(row: list[object], value_column: int) -> list[object]:
        values: list[object] = [headers[value_column]]
        values.extend(
            row[column_index]
            for column_index in range(min(len(headers), len(row)))
            if column_index != value_column
            and (
                _is_identity_column(column_index)
                or set(_table_label_terms(headers[column_index])).intersection(
                    {"measure", "measures", "metric", "metrics"}
                )
            )
        )
        return values

    # Compact inline table cells such as "Baseline PSNR: 40.30" carry the
    # complete association themselves. Include their header/row label only to
    # resolve an explicit metric axis.
    for row in rows:
        for column_index, cell in enumerate(row):
            if not _has_numbers(cell):
                continue
            metric_context: list[object] = [cell]
            if column_index < len(headers):
                metric_context.append(headers[column_index])
            if row:
                metric_context.append(row[0])
            actual_axes = _record_axis_terms(list(row))
            if column_index < len(headers):
                actual_axes.update(_table_axis_terms(headers[column_index]))
            if _matches_metric_axis(
                metric_context,
                actual_axes=actual_axes,
                allow_identity_metric_aliases=True,
            ) and _values_match_names(
                [cell],
                metric_values=metric_context,
                inline_value=True,
            ):
                return True

    for row0 in rows:
        row = list(row0)
        record_axes = _record_axis_terms(row)
        for column_index, cell in enumerate(row):
            if column_index >= len(headers) or not _has_numbers(cell):
                continue

            # Row-oriented table: method/dataset cells identify the record and
            # the target metric (plus any dataset qualifier) lives in the
            # current column header.
            row_axes = set(record_axes)
            row_axes.update(_table_axis_terms(headers[column_index]))
            row_metric_values = [headers[column_index]]
            if _matches_metric_axis(row_metric_values, actual_axes=row_axes) and _values_match_names(
                _row_identity_values(row, column_index),
                metric_values=row_metric_values,
            ):
                return True

            # Transposed metric table: the method is the value-column header
            # and the requested metric/condition lives on this record row.
            if (
                allow_transposed_layout
                and _matches_metric_axis(row, actual_axes=record_axes)
                and _values_match_names(
                _transposed_identity_values(row, column_index),
                metric_values=row,
                )
            ):
                return True
    return False


def _positive_int(value: object) -> int:
    try:
        out = int(value)
    except Exception:
        return 0
    return out if out > 0 else 0


def _truthy_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    raw = str(value or "").strip().lower()
    if not raw:
        return False
    return raw not in {"0", "false", "no", "off", "none", "null"}


def _normalize_provenance_primary_evidence(
    primary_evidence: dict | None,
    *,
    source_path: str = "",
    source_name: str = "",
) -> dict:
    if not isinstance(primary_evidence, dict):
        return {}
    out = {
        "source_path": str(primary_evidence.get("source_path") or primary_evidence.get("sourcePath") or source_path or "").strip() or None,
        "source_name": str(primary_evidence.get("source_name") or primary_evidence.get("sourceName") or source_name or "").strip() or None,
        "block_id": str(primary_evidence.get("block_id") or primary_evidence.get("blockId") or "").strip() or None,
        "anchor_id": str(primary_evidence.get("anchor_id") or primary_evidence.get("anchorId") or "").strip() or None,
        "heading_path": str(primary_evidence.get("heading_path") or primary_evidence.get("headingPath") or "").strip() or None,
        "snippet": str(primary_evidence.get("snippet") or "").strip() or None,
        "anchor_kind": str(primary_evidence.get("anchor_kind") or primary_evidence.get("anchorKind") or "").strip().lower() or None,
        "anchor_number": _positive_int(
            primary_evidence.get("anchor_number")
            or primary_evidence.get("anchorNumber")
            or primary_evidence.get("equation_number")
            or primary_evidence.get("equationNumber")
        ) or None,
        "selection_reason": str(primary_evidence.get("selection_reason") or primary_evidence.get("selectionReason") or "").strip() or None,
    }
    strict_locate_raw = primary_evidence.get("strict_locate")
    if strict_locate_raw is None:
        strict_locate_raw = primary_evidence.get("strictLocate")
    if strict_locate_raw is not None:
        out["strict_locate"] = bool(_truthy_bool(strict_locate_raw))
    alternatives: list[dict] = []
    for raw_alt in list(primary_evidence.get("alternatives") or []):
        alt = _normalize_provenance_primary_evidence(
            raw_alt if isinstance(raw_alt, dict) else {},
            source_path=str(out.get("source_path") or source_path or ""),
            source_name=str(out.get("source_name") or source_name or ""),
        )
        if alt:
            alt.pop("alternatives", None)
            alternatives.append(alt)
    if alternatives:
        out["alternatives"] = alternatives
    return {
        key: value
        for key, value in out.items()
        if value not in (None, "", [], {})
    }


def _primary_evidence_from_provenance_segments(
    *,
    segments: list[dict] | None,
    block_lookup: dict[str, dict] | None,
    source_path: str,
    source_name: str,
) -> dict:
    candidates: list[tuple[tuple[int, int, int, int, int], dict]] = []
    lookup = dict(block_lookup or {})
    for seg in list(segments or []):
        if not isinstance(seg, dict):
            continue
        block_id = str(seg.get("primary_block_id") or "").strip()
        if not block_id:
            continue
        locate_policy = str(seg.get("locate_policy") or seg.get("locatePolicy") or "").strip().lower()
        hit_level = str(seg.get("hit_level") or seg.get("hitLevel") or "").strip().lower()
        rank = (
            0 if locate_policy == "required" else (1 if locate_policy == "secondary" else 2),
            0 if bool(seg.get("must_locate")) else 1,
            0 if str(seg.get("evidence_mode") or "").strip().lower() == "direct" else 1,
            0 if hit_level == "exact" else (1 if hit_level == "block" else 2),
            int(seg.get("segment_index") or 0),
        )
        block = lookup.get(block_id) if isinstance(lookup.get(block_id), dict) else {}
        snippet = (
            str(seg.get("evidence_quote") or "").strip()
            or str(seg.get("anchor_text") or "").strip()
            or str(seg.get("text") or "").strip()
            or str(block.get("text") or "").strip()
        )
        candidates.append(
            (
                rank,
                {
                    "source_path": source_path,
                    "source_name": source_name,
                    "block_id": block_id,
                    "anchor_id": str(seg.get("primary_anchor_id") or block.get("anchor_id") or "").strip(),
                    "heading_path": str(seg.get("primary_heading_path") or block.get("heading_path") or "").strip(),
                    "snippet": snippet,
                    "anchor_kind": str(seg.get("anchor_kind") or "").strip().lower(),
                    "anchor_number": _positive_int(seg.get("equation_number")),
                    "selection_reason": str(seg.get("mapping_source") or "provenance_segment").strip(),
                    "strict_locate": bool(seg.get("must_locate"))
                    or locate_policy in {"required", "secondary"},
                },
            )
        )
    if not candidates:
        return {}
    candidates.sort(key=lambda item: item[0])
    alternatives = [item[1] for item in candidates[1:4]]
    primary = dict(candidates[0][1])
    if alternatives:
        primary["alternatives"] = alternatives
    return _normalize_provenance_primary_evidence(
        primary,
        source_path=source_path,
        source_name=source_name,
    )


def _normalize_fs_path_for_match(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        p = Path(raw).expanduser().resolve(strict=False)
    except Exception:
        p = Path(raw).expanduser()
    return str(p).replace("\\", "/").strip().lower()


def _source_basename_identity(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    name = Path(raw).name or raw
    low = str(name).strip().lower()
    low = re.sub(r"\.en\.md$", "", low, flags=re.IGNORECASE)
    low = re.sub(r"\.md$", "", low, flags=re.IGNORECASE)
    low = re.sub(r"\.pdf$", "", low, flags=re.IGNORECASE)
    low = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", low)
    return re.sub(r"\s+", " ", low).strip()


def _source_stem_identity(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        p = Path(raw)
        name = str(p.name or raw).strip()
    except Exception:
        name = raw
    return _source_basename_identity(name)


def _source_identities_match(left: str, right: str) -> bool:
    lhs = _source_basename_identity(left)
    rhs = _source_basename_identity(right)
    if (not lhs) or (not rhs):
        return False
    if lhs == rhs:
        return True
    short, long = (lhs, rhs) if len(lhs) <= len(rhs) else (rhs, lhs)
    if (len(short) >= 18) and (short in long):
        return True
    short_tokens = [tok for tok in short.split() if tok]
    long_tokens = [tok for tok in long.split() if tok]
    if (len(short_tokens) < 6) or (len(long_tokens) <= len(short_tokens)):
        return False
    prefix_len = 0
    while prefix_len < len(short_tokens) and prefix_len < len(long_tokens):
        if short_tokens[prefix_len] != long_tokens[prefix_len]:
            break
        prefix_len += 1
    suffix_len = 0
    while suffix_len < (len(short_tokens) - prefix_len) and suffix_len < len(long_tokens):
        if short_tokens[-(suffix_len + 1)] != long_tokens[-(suffix_len + 1)]:
            break
        suffix_len += 1
    return bool(prefix_len >= 4 and suffix_len >= 3 and (prefix_len + suffix_len) >= max(6, len(short_tokens) - 2))


def _normalize_support_resolution_surface(text: str) -> str:
    src = str(text or "")
    if not src:
        return ""
    src = _CITE_MARKER_RE.sub(" ", src)
    src = _SUPPORT_MARKER_RE.sub(" ", src)
    src = normalize_inline_markdown(src)
    src = re.sub(r"\s+([,.;:!?])", r"\1", src)
    return re.sub(r"\s+", " ", src).strip().lower()


def _resolve_first_existing_md_candidate_under_roots(
    candidates: list[Path],
    roots: list[Path | str | None],
) -> Path | None:
    seen_paths: set[str] = set()
    uniq_candidates: list[Path] = []
    for cand in candidates:
        key = _normalize_fs_path_for_match(str(cand))
        if (not key) or (key in seen_paths):
            continue
        seen_paths.add(key)
        uniq_candidates.append(cand)
    uniq_candidates.sort(key=lambda p: (0 if p.name.lower().endswith(".en.md") else 1, len(str(p))))
    for cand in uniq_candidates:
        resolved = resolve_existing_file_under_roots(cand, roots)
        if resolved is not None:
            return resolved
    return None


def _support_heading_with_figure_local(heading_path: str, *, figure_number: int) -> str:
    heading = str(heading_path or "").strip()
    try:
        fig_num = int(figure_number or 0)
    except Exception:
        fig_num = 0
    if fig_num <= 0:
        return heading
    if re.search(rf"(?i)\bfig(?:ure)?\.?\s*{int(fig_num)}\b", heading):
        return heading
    if heading:
        return f"{heading} / Figure {int(fig_num)}"
    return f"Figure {int(fig_num)}"


def _support_heading_with_box_local(heading_path: str, *, box_number: int) -> str:
    heading = str(heading_path or "").strip()
    try:
        box_num = int(box_number or 0)
    except Exception:
        box_num = 0
    if box_num <= 0:
        return heading
    if re.search(rf"(?i)\bbox\s*{int(box_num)}\b", heading):
        return heading
    if heading:
        return f"{heading} / Box {int(box_num)}"
    return f"Box {int(box_num)}"


def _support_heading_for_box_target_local(
    heading_path: str,
    *,
    box_number: int,
    box_only: bool,
) -> str:
    try:
        box_num = int(box_number or 0)
    except Exception:
        box_num = 0
    if box_num <= 0:
        return str(heading_path or "").strip()
    if box_only:
        return f"Box {int(box_num)}"
    return _support_heading_with_box_local(heading_path, box_number=box_num)


def _plain_text_support_locate_anchor_local(text: str) -> str:
    plain = str(text or "").strip()
    if not plain:
        return ""
    plain = plain.replace("\\ge", ">=").replace("\\le", "<=").replace("\\log", "log")
    plain = re.sub(r"\$+", "", plain)
    plain = re.sub(r"\s+", " ", plain).strip()
    return plain


def _should_skip_broad_support_slot_binding_local(
    seg: dict,
    *,
    support_claim_type: str,
    support_locate_anchor: str,
    support_heading_path: str,
    support_target_fig: int,
    support_target_box: int,
    support_panel_letters: list[str],
    support_requested_sections: list[str],
    support_ref_candidates: list[int],
    resolved_ref_num: int,
    block_text: str = "",
) -> bool:
    claim_type = str(support_claim_type or "").strip().lower()
    if claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}:
        return False
    if int(support_target_fig or 0) > 0 or int(support_target_box or 0) > 0:
        return False
    if list(support_panel_letters or []) or list(support_requested_sections or []):
        return False
    if int(resolved_ref_num or 0) > 0:
        return False
    segment_surface = "\n".join(
        part
        for part in [
            str(seg.get("text") or "").strip(),
            str(seg.get("raw_markdown") or "").strip(),
        ]
        if str(part or "").strip()
    )
    if not segment_surface:
        return False
    existing_anchor = str(seg.get("anchor_text") or seg.get("evidence_quote") or "").strip()
    existing_heading = str(seg.get("primary_heading_path") or "").strip()
    if not existing_anchor and not existing_heading:
        return False
    existing_overlap = max(
        _text_token_overlap_score(segment_surface, existing_anchor),
        _text_token_overlap_score(segment_surface, existing_heading),
    )
    if existing_overlap < 0.22:
        return False
    support_overlap = max(
        _text_token_overlap_score(segment_surface, support_locate_anchor),
        _text_token_overlap_score(segment_surface, block_text),
        _text_token_overlap_score(existing_anchor, support_locate_anchor),
    )
    return support_overlap < 0.14


def _support_slot_segment_overlap_local(
    seg: dict,
    *,
    support_locate_anchor: str,
    block_text: str = "",
) -> float:
    segment_surface = "\n".join(
        part
        for part in [
            str(seg.get("text") or "").strip(),
            str(seg.get("raw_markdown") or "").strip(),
            str(seg.get("anchor_text") or "").strip(),
        ]
        if str(part or "").strip()
    )
    if not segment_surface:
        return 0.0
    return max(
        _text_token_overlap_score(segment_surface, support_locate_anchor),
        _text_token_overlap_score(segment_surface, block_text),
    )


def _canonicalize_support_segment_heading(seg: dict) -> dict:
    seg_out = dict(seg or {})
    heading = str(seg_out.get("primary_heading_path") or "").strip()
    support_claim_type = str(seg_out.get("support_slot_claim_type") or "").strip().lower()
    claim_type = str(seg_out.get("claim_type") or "").strip().lower()
    anchor_kind = str(seg_out.get("anchor_kind") or "").strip().lower()
    support_locate_anchor = str(seg_out.get("support_locate_anchor") or "").strip()
    segment_probe = "\n".join(
        part
        for part in [
            heading,
            str(seg_out.get("anchor_text") or "").strip(),
            support_locate_anchor,
            str(seg_out.get("evidence_quote") or "").strip(),
            str(seg_out.get("text") or "").strip(),
            str(seg_out.get("raw_markdown") or "").strip(),
        ]
        if str(part or "").strip()
    )
    segment_mentions_figure = bool(
        re.search(r"\b(?:figure|fig(?:ure)?\.?|panel|caption)\b", segment_probe, flags=re.IGNORECASE)
    )
    try:
        support_target_fig = int(seg_out.get("support_slot_figure_number") or 0)
    except Exception:
        support_target_fig = 0
    if support_target_fig <= 0:
        for raw_fig in (
            seg_out.get("paper_figure_number"),
            seg_out.get("anchor_target_number"),
            seg_out.get("figure_number"),
            seg_out.get("number"),
        ):
            try:
                support_target_fig = int(raw_fig or 0)
            except Exception:
                support_target_fig = 0
            if support_target_fig > 0:
                break
    figure_like_segment = bool(
        support_claim_type in {"figure_claim", "figure_panel"}
        or claim_type in {"figure_claim", "figure_panel"}
        or anchor_kind == "figure"
        or str(seg_out.get("figure_id") or "").strip()
    )
    exact_support_claim = support_claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}
    if support_target_fig <= 0 and figure_like_segment:
        support_target_fig = int(
            _extract_figure_number(
                segment_probe
            )
            or 0
        )
    if support_target_fig > 0 and (not figure_like_segment) and (not segment_mentions_figure) and (not exact_support_claim):
        support_target_fig = 0
    try:
        support_target_box = int(seg_out.get("support_slot_box_number") or 0)
    except Exception:
        support_target_box = 0
    support_panel_letters = [
        str(ch or "").strip().lower()
        for ch in list(seg_out.get("support_slot_panel_letters") or [])
        if str(ch or "").strip()
    ]
    if support_claim_type != "figure_panel" and support_target_fig <= 0:
        support_panel_letters = []
    box_only = bool(
        support_target_box > 0
        and support_target_fig <= 0
        and not support_panel_letters
    )
    heading = _support_heading_with_figure_local(
        heading,
        figure_number=int(support_target_fig or 0),
    )
    heading = _support_heading_for_box_target_local(
        heading,
        box_number=int(support_target_box or 0),
        box_only=box_only,
    )
    if heading:
        seg_out["primary_heading_path"] = heading
    if support_target_box > 0 and support_locate_anchor:
        plain_anchor = _plain_text_support_locate_anchor_local(support_locate_anchor)
        if plain_anchor:
            seg_out["support_locate_anchor"] = plain_anchor[:900]
    if support_locate_anchor and (support_target_fig > 0 or support_target_box > 0):
        seg_out["locate_policy"] = "required"
        seg_out["locate_surface_policy"] = "primary"
        seg_out["must_locate"] = True
    return seg_out


def _annotate_segments_with_support_resolution(
    segments: list[dict],
    *,
    support_resolution: list[dict] | None,
    block_lookup: dict[str, dict],
    anchor_lookup_by_anchor_id: dict[str, dict] | None = None,
) -> list[dict]:
    anchor_lookup = anchor_lookup_by_anchor_id or {}
    records: list[dict] = []
    for item in list(support_resolution or []):
        if not isinstance(item, dict):
            continue
        rec = _normalize_paper_guide_support_resolution(item)
        # Important: the contracts layer defaults missing `segment_index` to 0.
        # Preserve whether the caller provided a usable segment index, but allow
        # negative sentinels (for example -1 from deterministic exact-support
        # postprocess) to fall back to surface-based matching.
        try:
            raw_segment_index = item.get("segment_index")
            segment_index_value = (
                int(raw_segment_index)
                if (raw_segment_index is not None and str(raw_segment_index).strip())
                else -1
            )
        except Exception:
            segment_index_value = -1
        rec["_segment_index_provided"] = bool(
            ("segment_index" in item)
            and (item.get("segment_index") is not None)
            and (segment_index_value >= 0)
        )
        records.append(rec)
    if not records:
        return list(segments or [])
    by_segment_index: dict[int, list[tuple[int, dict]]] = {}
    by_surface: dict[str, list[tuple[int, dict]]] = {}
    for idx, rec in enumerate(records):
        try:
            raw_seg_idx = rec.get("segment_index")
            seg_idx = int(raw_seg_idx) if raw_seg_idx is not None else -1
        except Exception:
            seg_idx = -1
        if bool(rec.get("_segment_index_provided")) and seg_idx >= 0:
            by_segment_index.setdefault(seg_idx, []).append((idx, rec))
        # Keep exact-surface fallback even when a segment index was supplied.
        # The grounding splitter numbers prose segments while provenance keeps
        # Markdown line-oriented indices, so the two valid indices can differ.
        # An exact normalized surface is safer than attaching the record to a
        # different paragraph merely because its ordinal happens to match.
        rec_norm = _normalize_support_resolution_surface(str(rec.get("segment_text") or ""))
        if rec_norm:
            by_surface.setdefault(rec_norm, []).append((idx, rec))
    used: set[int] = set()
    out: list[dict] = []
    for ordinal_idx, seg in enumerate(segments or []):
        seg_out = dict(seg or {})
        seg_norm = _normalize_support_resolution_surface(
            str(seg_out.get("raw_markdown") or seg_out.get("text") or "")
        )
        chosen_idx = -1
        rec: dict | None = None

        direct_rows = [
            (idx, item)
            for idx, item in list(by_segment_index.get(int(ordinal_idx), []) or [])
            if idx not in used
        ]
        if direct_rows:
            surface_direct_rows = [
                (idx, item)
                for idx, item in direct_rows
                if _normalize_support_resolution_surface(str(item.get("segment_text") or ""))
                == seg_norm
            ]
            index_only_rows = [
                (idx, item)
                for idx, item in direct_rows
                if not _normalize_support_resolution_surface(
                    str(item.get("segment_text") or "")
                )
            ]
            if surface_direct_rows:
                direct_rows = surface_direct_rows
            elif index_only_rows:
                # Some exact figure-panel records intentionally carry only an
                # ordinal and locator. They remain valid index bindings; the
                # mismatch guard applies only when the producer also supplied a
                # contradictory segment surface.
                direct_rows = index_only_rows
            elif seg_norm:
                direct_rows = []
        if direct_rows:
            direct_rows.sort(
                key=lambda pair: (
                    1 if str(pair[1].get("block_id") or "").strip() else 0,
                    1 if int(pair[1].get("resolved_ref_num") or 0) > 0 else 0,
                    len(str(pair[1].get("locate_anchor") or "").strip()),
                ),
                reverse=True,
            )
            chosen_idx, rec = direct_rows[0]
        if rec is None and seg_norm:
            exact_rows = [
                (idx, item)
                for idx, item in list(by_surface.get(seg_norm, []) or [])
                if idx not in used
            ]
            if exact_rows:
                exact_rows.sort(
                    key=lambda pair: (
                        1 if str(pair[1].get("block_id") or "").strip() else 0,
                        1 if int(pair[1].get("resolved_ref_num") or 0) > 0 else 0,
                        len(str(pair[1].get("locate_anchor") or "").strip()),
                    ),
                    reverse=True,
                )
                chosen_idx, rec = exact_rows[0]

        if chosen_idx >= 0 and isinstance(rec, dict):
            used.add(chosen_idx)
            support_doc_k = int(rec.get("doc_idx") or 0)
            support_slot_claim_type = str(rec.get("claim_type") or "").strip()
            support_slot_cite_policy = str(rec.get("cite_policy") or "").strip()
            support_ref_candidates = [
                int(n)
                for n in list(rec.get("candidate_refs") or [])
                if str(n).strip().isdigit() and int(n) > 0
            ]
            resolved_ref_num = int(rec.get("resolved_ref_num") or 0)
            citation_resolution_mode = str(rec.get("citation_resolution_mode") or "").strip()
            support_claim_type = str(rec.get("claim_type") or "").strip().lower()
            support_locate_anchor = str(rec.get("locate_anchor") or "").strip()
            support_heading_path = str(rec.get("heading_path") or "").strip()
            support_target_scope = dict(rec.get("target_scope") or {}) if isinstance(rec.get("target_scope"), dict) else {}
            try:
                support_target_fig = int(rec.get("figure_number") or support_target_scope.get("target_figure_num") or 0)
            except Exception:
                support_target_fig = 0
            support_target_figure_scope = normalize_figure_scope(
                rec.get("figure_scope") or support_target_scope.get("target_figure_scope")
            )
            if support_target_fig > 0 and not support_target_figure_scope:
                support_target_figure_scope = "main"
            support_target_figure_key = str(rec.get("figure_key") or "").strip() or (
                f"{support_target_figure_scope}:{support_target_fig}"
                if support_target_figure_scope and support_target_fig > 0
                else ""
            )
            try:
                support_target_box = int(rec.get("box_number") or 0)
            except Exception:
                support_target_box = 0
            if support_target_box <= 0:
                for raw_box in list(support_target_scope.get("requested_boxes") or []):
                    try:
                        support_target_box = int(raw_box)
                    except Exception:
                        continue
                    if support_target_box > 0:
                        break
            support_panel_letters = [
                str(ch or "").strip().lower()
                for ch in list(rec.get("panel_letters") or support_target_scope.get("target_panel_letters") or [])
                if str(ch or "").strip()
            ]
            if support_claim_type != "figure_panel" and support_target_fig <= 0:
                support_panel_letters = []
            support_requested_sections = [
                str(sec or "").strip().lower()
                for sec in list(support_target_scope.get("requested_sections") or [])
                if str(sec or "").strip()
            ]
            support_is_box_only = bool(
                support_target_box > 0
                and not support_target_fig
                and not support_panel_letters
                and not support_requested_sections
            )
            seg_out["support_slot_figure_number"] = int(support_target_fig or 0)
            if support_target_figure_scope:
                seg_out["support_slot_figure_scope"] = support_target_figure_scope
                seg_out["figure_scope"] = support_target_figure_scope
            if support_target_figure_key:
                seg_out["figure_key"] = support_target_figure_key
            seg_out["support_slot_box_number"] = int(support_target_box or 0)
            seg_out["support_slot_panel_letters"] = list(support_panel_letters)
            block_id = str(rec.get("block_id") or "").strip()
            rec_anchor_id = str(rec.get("anchor_id") or "").strip()
            block = block_lookup.get(block_id) if block_id else None
            if not isinstance(block, dict) and rec_anchor_id:
                block = anchor_lookup.get(rec_anchor_id)
                if isinstance(block, dict):
                    block_id = str(block.get("block_id") or "").strip()
                    if not rec_anchor_id:
                        rec_anchor_id = str(block.get("anchor_id") or "").strip()
            block_text = str((block or {}).get("raw_text") or (block or {}).get("text") or "").strip() if isinstance(block, dict) else ""
            segment_probe = " ".join(
                [
                    str(seg_out.get("text") or "").strip(),
                    str(seg_out.get("raw_markdown") or "").strip(),
                    str(seg_out.get("anchor_text") or "").strip(),
                ]
            )
            segment_mentions_figure = bool(
                re.search(r"\b(?:figure|fig(?:ure)?\.?|panel|caption)\b", segment_probe, flags=re.IGNORECASE)
            )
            exact_support_claim = support_claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}
            if _should_skip_broad_support_slot_binding_local(
                seg_out,
                support_claim_type=support_claim_type,
                support_locate_anchor=support_locate_anchor,
                support_heading_path=support_heading_path,
                support_target_fig=int(support_target_fig or 0),
                support_target_box=int(support_target_box or 0),
                support_panel_letters=list(support_panel_letters),
                support_requested_sections=list(support_requested_sections),
                support_ref_candidates=list(support_ref_candidates),
                resolved_ref_num=int(resolved_ref_num or 0),
                block_text=block_text,
            ):
                out.append(seg_out)
                continue
            if isinstance(block, dict):
                block_heading = str(block.get("heading_path") or "").strip()
                try:
                    block_fig_num = int(block.get("number") or 0)
                except Exception:
                    block_fig_num = 0
                if block_fig_num <= 0:
                    block_fig_num = int(_extract_figure_number(f"{block_heading}\n{block_text[:1200]}") or 0)
                block_is_figure_like = bool(
                    int(support_target_fig or 0) > 0
                    or block_fig_num > 0
                    or str(block.get("kind") or "").strip().lower() == "figure"
                    or re.search(r"\b(?:figure|fig(?:ure)?\.?|panel|caption)\b", f"{block_heading}\n{block_text[:800]}", flags=re.IGNORECASE)
                )
                canonical_heading = support_heading_path or block_heading
                canonical_heading = _support_heading_with_figure_local(
                    canonical_heading,
                    figure_number=int(support_target_fig or block_fig_num or 0),
                )
                canonical_heading = _support_heading_for_box_target_local(
                    canonical_heading,
                    box_only=support_is_box_only,
                    box_number=int(support_target_box or 0),
                )
                figure_like_overlap_too_low = bool(
                    block_is_figure_like
                    and (not segment_mentions_figure)
                    and support_claim_type != "figure_panel"
                    and _support_slot_segment_overlap_local(
                        seg_out,
                        support_locate_anchor=support_locate_anchor,
                        block_text=block_text,
                    )
                    < 0.22
                )
                allow_support_slot_rebind = not (
                    block_is_figure_like and (not segment_mentions_figure) and (not exact_support_claim)
                )
                if allow_support_slot_rebind and figure_like_overlap_too_low:
                    allow_support_slot_rebind = False
                if not allow_support_slot_rebind:
                    out.append(seg_out)
                    continue
                old_primary = str(seg_out.get("primary_block_id") or "").strip()
                seg_out["primary_block_id"] = block_id
                seg_out["primary_anchor_id"] = str(block.get("anchor_id") or "").strip()
                seg_out["primary_heading_path"] = canonical_heading
                seg_out["evidence_block_ids"] = _dedupe_str_items(
                    [block_id] + list(seg_out.get("evidence_block_ids") or [])
                )
                seg_out["support_block_ids"] = _dedupe_str_items(
                    ([old_primary] if old_primary and old_primary != block_id else [])
                    + list(seg_out.get("support_block_ids") or [])
                )
                seg_out["mapping_source"] = "support_slot"
                if str(seg_out.get("evidence_mode") or "").strip().lower() == "synthesis":
                    seg_out["evidence_mode"] = "direct"
                if support_claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}:
                    seg_out["claim_type"] = support_claim_type
                # For exact-support style records (method_detail / prior_work / caption clause),
                # the locate anchor itself should be the visible jump target even if the
                # initial fast mapping picked a nearby but wrong block.
                if support_locate_anchor and support_claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}:
                    seg_out["anchor_text"] = support_locate_anchor[:900]
                    seg_out["evidence_quote"] = support_locate_anchor[:900]
                if not str(seg_out.get("anchor_text") or "").strip():
                    seg_out["anchor_text"] = str(rec.get("locate_anchor") or "").strip()[:900]
            elif block_id:
                # The resolved support record may reference a block that isn't present in the current
                # provenance lookup (for example, an implicit caption paragraph that wasn't retrieved as a hit).
                # Still bind the jump target to the resolved block id/anchor id so locate scroll can succeed.
                canonical_heading = support_heading_path or str(seg_out.get("primary_heading_path") or "").strip()
                canonical_heading = _support_heading_with_figure_local(
                    canonical_heading,
                    figure_number=int(support_target_fig or 0),
                )
                canonical_heading = _support_heading_for_box_target_local(
                    canonical_heading,
                    box_only=support_is_box_only,
                    box_number=int(support_target_box or 0),
                )
                heading_is_figure_like = bool(
                    int(support_target_fig or 0) > 0
                    or re.search(r"\b(?:figure|fig(?:ure)?\.?|panel|caption)\b", canonical_heading, flags=re.IGNORECASE)
                )
                figure_like_overlap_too_low = bool(
                    heading_is_figure_like
                    and (not segment_mentions_figure)
                    and support_claim_type != "figure_panel"
                    and _support_slot_segment_overlap_local(
                        seg_out,
                        support_locate_anchor=support_locate_anchor,
                        block_text="",
                    )
                    < 0.22
                )
                allow_support_slot_rebind = not (
                    heading_is_figure_like and (not segment_mentions_figure) and (not exact_support_claim)
                )
                if allow_support_slot_rebind and figure_like_overlap_too_low:
                    allow_support_slot_rebind = False
                if not allow_support_slot_rebind:
                    out.append(seg_out)
                    continue
                old_primary = str(seg_out.get("primary_block_id") or "").strip()
                seg_out["primary_block_id"] = block_id
                if rec_anchor_id:
                    seg_out["primary_anchor_id"] = rec_anchor_id
                if canonical_heading:
                    seg_out["primary_heading_path"] = canonical_heading
                seg_out["evidence_block_ids"] = _dedupe_str_items(
                    [block_id] + list(seg_out.get("evidence_block_ids") or [])
                )
                seg_out["support_block_ids"] = _dedupe_str_items(
                    ([old_primary] if old_primary and old_primary != block_id else [])
                    + list(seg_out.get("support_block_ids") or [])
                )
                seg_out["mapping_source"] = "support_slot"
                if str(seg_out.get("evidence_mode") or "").strip().lower() == "synthesis":
                    seg_out["evidence_mode"] = "direct"
                if support_claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}:
                    seg_out["claim_type"] = support_claim_type
                if support_locate_anchor and support_claim_type in {"prior_work", "method_detail", "doc_map", "figure_panel"}:
                    seg_out["anchor_text"] = support_locate_anchor[:900]
                    seg_out["evidence_quote"] = support_locate_anchor[:900]
                if not str(seg_out.get("anchor_text") or "").strip():
                    seg_out["anchor_text"] = str(rec.get("locate_anchor") or "").strip()[:900]
            elif support_heading_path:
                support_heading_path = _support_heading_with_figure_local(
                    support_heading_path,
                    figure_number=int(support_target_fig or 0),
                )
                support_heading_path = _support_heading_for_box_target_local(
                    support_heading_path,
                    box_only=support_is_box_only,
                    box_number=int(support_target_box or 0),
                )
                seg_out["primary_heading_path"] = support_heading_path
            else:
                fallback_heading = str(seg_out.get("primary_heading_path") or "").strip()
                fallback_heading = _support_heading_with_figure_local(
                    fallback_heading,
                    figure_number=int(support_target_fig or 0),
                )
                fallback_heading = _support_heading_for_box_target_local(
                    fallback_heading,
                    box_only=support_is_box_only,
                    box_number=int(support_target_box or 0),
                )
                if fallback_heading:
                    seg_out["primary_heading_path"] = fallback_heading
            seg_out["support_doc_k"] = support_doc_k
            seg_out["support_slot_claim_type"] = support_slot_claim_type
            seg_out["support_slot_cite_policy"] = support_slot_cite_policy
            seg_out["support_ref_candidates"] = list(support_ref_candidates)
            seg_out["resolved_ref_num"] = int(resolved_ref_num or 0)
            seg_out["citation_resolution_mode"] = citation_resolution_mode
            seg_out["support_slot_figure_number"] = int(support_target_fig or 0)
            seg_out["support_slot_box_number"] = int(support_target_box or 0)
            seg_out["support_slot_panel_letters"] = list(support_panel_letters)
            if support_locate_anchor:
                seg_out["support_locate_anchor"] = support_locate_anchor[:900]
            if support_locate_anchor:
                seg_out["locate_policy"] = "required"
                seg_out["locate_surface_policy"] = "primary"
                seg_out["must_locate"] = True
            if support_claim_type == "figure_panel" and support_locate_anchor:
                seg_out["anchor_text"] = support_locate_anchor[:900]
                seg_out["evidence_quote"] = support_locate_anchor[:900]
                if str(rec_anchor_id or "").strip().lower().startswith("fg_"):
                    # Only force a figure-asset anchor when the resolved record anchor looks like a figure id.
                    # For panel-clause exact support, the jump target should remain the caption paragraph.
                    seg_out["claim_type"] = "figure_claim"
                    seg_out["anchor_kind"] = "figure"
        out.append(seg_out)
    return out


def _anchor_row_to_provenance_block(raw: dict | None) -> dict:
    row = dict(raw or {}) if isinstance(raw, dict) else {}
    block_id = str(row.get("block_id") or "").strip()
    if not block_id:
        return {}
    text = str(row.get("text") or "").strip()
    out = {
        "block_id": block_id,
        "anchor_id": str(row.get("anchor_id") or "").strip(),
        "kind": str(row.get("kind") or "").strip() or "paragraph",
        "heading_path": str(row.get("heading_path") or "").strip(),
        "order_index": int(row.get("order_index") or 0),
        "line_start": int(row.get("line_start") or 0),
        "line_end": int(row.get("line_end") or 0),
        "text": text,
        "raw_text": text,
    }
    try:
        number = int(row.get("number") or row.get("paper_figure_number") or 0)
    except Exception:
        number = 0
    if number > 0:
        out["number"] = number
    for key in (
        "paper_figure_number",
        "figure_scope",
        "figure_key",
        "figure_id",
        "figure_ident",
        "figure_role",
        "linked_figure_block_id",
        "asset_name",
        "asset_name_alias",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = value.strip()
        elif isinstance(value, int) and value > 0:
            out[key] = value
    if number > 0 and str(row.get("kind") or "").strip().lower() == "figure":
        out.setdefault("paper_figure_number", number)
    return out


def _build_anchor_provenance_lookup(anchor_rows: list[dict] | None) -> tuple[dict[str, dict], dict[str, dict]]:
    by_block: dict[str, dict] = {}
    by_anchor: dict[str, dict] = {}
    for raw in list(anchor_rows or []):
        block = _anchor_row_to_provenance_block(raw)
        if not block:
            continue
        block_id = str(block.get("block_id") or "").strip()
        anchor_id = str(block.get("anchor_id") or "").strip()
        if block_id and block_id not in by_block:
            by_block[block_id] = dict(block)
        if anchor_id and anchor_id not in by_anchor:
            by_anchor[anchor_id] = dict(block)
    return by_block, by_anchor


def _default_anchor_kind_for_block(block: dict | None) -> str:
    kind = str((block or {}).get("kind") or "").strip().lower()
    if kind == "equation":
        return "equation"
    if kind == "figure":
        return "figure"
    if kind in {"blockquote", "quote"}:
        return kind
    return "sentence" if kind else ""


def _backfill_segment_primary_blocks_from_anchor_lookup(
    segments: list[dict] | None,
    *,
    block_lookup: dict[str, dict],
    anchor_lookup_by_anchor_id: dict[str, dict] | None = None,
) -> list[dict]:
    anchor_lookup = anchor_lookup_by_anchor_id or {}
    out: list[dict] = []
    for seg0 in list(segments or []):
        if not isinstance(seg0, dict):
            continue
        seg = dict(seg0)
        locate_policy = str(seg.get("locate_policy") or "").strip().lower()
        if locate_policy == "hidden" and (not bool(seg.get("must_locate"))):
            out.append(seg)
            continue
        primary_block_id = str(seg.get("primary_block_id") or "").strip()
        primary_anchor_id = str(seg.get("primary_anchor_id") or "").strip()
        block = block_lookup.get(primary_block_id) if primary_block_id else None
        if not isinstance(block, dict) and primary_anchor_id:
            block = anchor_lookup.get(primary_anchor_id)
            if isinstance(block, dict):
                primary_block_id = str(block.get("block_id") or "").strip()
        if not isinstance(block, dict):
            out.append(seg)
            continue
        if primary_block_id:
            seg["primary_block_id"] = primary_block_id
            seg["evidence_block_ids"] = _dedupe_str_items(
                [primary_block_id] + list(seg.get("evidence_block_ids") or [])
            )
        if not primary_anchor_id:
            primary_anchor_id = str(block.get("anchor_id") or "").strip()
        if primary_anchor_id:
            seg["primary_anchor_id"] = primary_anchor_id
        if not str(seg.get("primary_heading_path") or "").strip():
            seg["primary_heading_path"] = str(block.get("heading_path") or "").strip()
        if not str(seg.get("anchor_kind") or "").strip():
            seg["anchor_kind"] = _default_anchor_kind_for_block(block)
        if not (
            str(seg.get("anchor_text") or "").strip()
            or str(seg.get("evidence_quote") or "").strip()
        ):
            block_text = str(block.get("raw_text") or block.get("text") or "").strip()
            if block_text:
                seg["anchor_text"] = block_text[:900]
        out.append(seg)
    return out


def _resolve_paper_guide_md_path(
    source_path: str,
    *,
    md_root: Path | str | None = None,
    db_dir: Path | str | None = None,
    pdf_root: Path | str | None = None,
) -> Path | None:
    raw = str(source_path or "").strip()
    if not raw:
        return None
    src = Path(raw).expanduser()
    md_roots = unique_resolved_roots([
        md_root,
        db_dir,
        (Path(db_dir).expanduser() / "db") if db_dir else None,
        (Path(db_dir).expanduser().parent / "md_output") if db_dir else None,
    ])
    try:
        if src.is_file() and src.suffix.lower().endswith(".md"):
            resolved_direct = resolve_existing_file_under_roots(src, md_roots)
            if resolved_direct is not None:
                return resolved_direct
            # A configured Markdown corpus may be a sibling of the index
            # directory with an arbitrary name (for example ``md`` rather
            # than the legacy ``md_output``).  In that layout, ``docs.json``
            # is the authoritative allow-list: accept only the exact existing
            # source path recorded by the index.  This retains the outside-
            # root guard without breaking source scans under path overrides.
            if db_dir:
                docs_path = Path(db_dir).expanduser() / "docs.json"
                try:
                    docs_payload = json.loads(docs_path.read_text(encoding="utf-8"))
                except Exception:
                    docs_payload = {}
                requested = resolved_path(src)
                if requested is not None and isinstance(docs_payload, dict):
                    for raw_doc in docs_payload.values():
                        if not isinstance(raw_doc, dict):
                            continue
                        indexed = resolved_path(raw_doc.get("path"))
                        if indexed is not None and indexed == requested and indexed.is_file():
                            return indexed
            return None
    except Exception:
        pass

    if src.suffix.lower() != ".pdf":
        return None

    pdf_roots = unique_resolved_roots([pdf_root])
    if pdf_roots and not src.is_absolute():
        src = pdf_roots[0] / src
    resolved_src = resolved_path(src)
    if resolved_src is None:
        return None
    if pdf_roots and not path_is_within_roots(resolved_src, pdf_roots):
        return None
    source_parent_allowed = (not pdf_roots) or path_is_within_roots(resolved_src, pdf_roots)

    roots: list[Path] = []
    roots.extend(md_roots)
    if source_parent_allowed:
        try:
            roots.append(resolved_src.parent)
        except Exception:
            pass

    uniq_roots: list[Path] = []
    seen_roots: set[str] = set()
    for root in roots:
        key = _normalize_fs_path_for_match(str(root))
        if (not key) or (key in seen_roots):
            continue
        seen_roots.add(key)
        uniq_roots.append(root)

    for root in uniq_roots:
        try:
            _md_dir, md_main, md_exists = _resolve_md_output_paths(root, resolved_src)
        except Exception:
            continue
        if md_exists:
            resolved_md = resolve_existing_file_under_roots(md_main, [root])
            if resolved_md is not None:
                return resolved_md
        try:
            root_path = Path(root).expanduser()
        except Exception:
            continue
        if not root_path.exists() or (not root_path.is_dir()):
            continue
        target_identity = _source_stem_identity(str(resolved_src))
        if not target_identity:
            continue
        fallback_candidates: list[Path] = []
        try:
            for child in root_path.iterdir():
                child_name = str(child.name or "").strip()
                if not child_name:
                    continue
                child_identity = _source_basename_identity(child_name)
                if not _source_identities_match(child_identity, target_identity):
                    continue
                if child.is_dir():
                    canonical = child / f"{child.name}.en.md"
                    output_md = child / "output.md"
                    if canonical.is_file():
                        fallback_candidates.append(canonical)
                    if output_md.is_file():
                        fallback_candidates.append(output_md)
                    try:
                        fallback_candidates.extend(
                            cand
                            for cand in child.glob("*.md")
                            if cand.is_file() and cand.name.lower() not in {"assets_manifest.md"}
                        )
                    except Exception:
                        pass
                elif child.is_file() and child.suffix.lower().endswith(".md"):
                    fallback_candidates.append(child)
        except Exception:
            fallback_candidates = []
        if fallback_candidates:
            resolved_candidate = _resolve_first_existing_md_candidate_under_roots(fallback_candidates, [root])
            if resolved_candidate is not None:
                return resolved_candidate

    return None


def _is_hit_from_bound_source(
    hit: dict,
    *,
    bound_source_path: str,
    bound_source_name: str,
) -> bool:
    meta = (hit or {}).get("meta", {}) or {}
    hit_source = str(meta.get("source_path") or "").strip()
    if not hit_source:
        return False
    hit_path_norm = _normalize_fs_path_for_match(hit_source)
    if not hit_path_norm:
        return False

    target_path_norm = _normalize_fs_path_for_match(bound_source_path)
    if target_path_norm:
        if hit_path_norm == target_path_norm:
            return True
        hit_stem = _source_stem_identity(hit_source)
        target_stem = _source_stem_identity(bound_source_path)
        if target_stem and hit_stem and _source_identities_match(hit_stem, target_stem) and (len(target_stem) >= 8):
            return True
        return False

    target_name = _source_basename_identity(bound_source_name)
    if not target_name:
        return False
    hit_stem = _source_stem_identity(hit_source)
    return bool(hit_stem and _source_identities_match(hit_stem, target_name))


def _is_display_formula_segment(text: str, *, segment_kind: str = "") -> bool:
    src = str(text or "").strip()
    if not src:
        return False
    if _DISPLAY_EQ_SEG_RE.search(src):
        return True
    if _EQ_ENV_SEG_RE.search(src):
        return True
    if "\\[" in src and "\\]" in src:
        return True

    n0 = extract_equation_number(src)
    if n0 > 0 and has_equation_signal(src):
        return True

    if not has_equation_signal(src):
        return False

    clean = normalize_inline_markdown(src)
    if not clean:
        return False
    latin_words = len(_LATIN_WORD_RE.findall(clean))
    cjk_words = len(_CJK_WORD_RE.findall(clean))
    formula_tokens = len(_FORMULA_TOKEN_RE.findall(src))
    non_empty_lines = [line for line in src.splitlines() if str(line).strip()]
    kind = str(segment_kind or "").strip().lower()

    if formula_tokens >= 8 and (latin_words + cjk_words) <= 12 and len(non_empty_lines) <= 3:
        return True
    if kind == "paragraph" and formula_tokens >= 10 and (latin_words + cjk_words) <= 14:
        return True
    return False


def _formula_token_overlap_score(a: str, b: str) -> float:
    ta = set(_FORMULA_CMD_RE.findall(str(a or "")))
    tb = set(_FORMULA_CMD_RE.findall(str(b or "")))
    if not ta or not tb:
        return 0.0
    overlap = sum(1 for token in ta if token in tb)
    return float(overlap) / (max(1.0, (len(ta) * len(tb)) ** 0.5))


def _text_token_overlap_score(a: str, b: str) -> float:
    x = normalize_match_text(a)
    y = normalize_match_text(b)
    if (not x) or (not y):
        return 0.0
    ta = set(re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{1,2}", x))
    tb = set(re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{1,2}", y))
    if not ta or not tb:
        return 0.0
    overlap = sum(1 for token in ta if token in tb)
    return float(overlap) / (max(1.0, (len(ta) * len(tb)) ** 0.5))


def _normalize_formula_compare_text(text: str) -> str:
    src = str(text or "")
    if not src:
        return ""
    s = src.lower()
    s = re.sub(r"\$+", "", s)
    s = re.sub(r"\\tag\{\s*\d{1,4}\s*\}", "", s)
    s = re.sub(r"\\(?:left|right|mathbf|mathrm|mathit|boldsymbol|operatorname)\b", "", s)
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\\[,;:!]", "", s)
    s = re.sub(r"\s+", "", s)
    return s[:2000]


def _formula_char_similarity(a: str, b: str) -> float:
    x = _normalize_formula_compare_text(a)
    y = _normalize_formula_compare_text(b)
    if (not x) or (not y):
        return 0.0
    try:
        return provenance_similarity(x, y)
    except Exception:
        return 0.0


def _segment_snippet_aliases(text: str) -> list[str]:
    src = normalize_inline_markdown(str(text or ""))
    if not src:
        return []
    aliases: list[str] = []
    seen: set[str] = set()

    def _push(raw: str) -> None:
        key = normalize_match_text(str(raw or ""))
        if (not key) or (key in seen):
            return
        seen.add(key)
        aliases.append(key[:360])

    _push(src)
    if len(src) > 200:
        _push(src[:200])

    sent_list = [s.strip() for s in _SEG_SENT_SPLIT_RE.split(src) if str(s).strip()]
    if sent_list:
        first = sent_list[0]
        if len(first) >= 14:
            _push(first)
        if len(sent_list) >= 2:
            pair = f"{sent_list[0]} {sent_list[1]}".strip()
            if len(pair) >= 18:
                _push(pair)

    return aliases[:6]


def _strip_provenance_noise_text(text: str) -> str:
    src = normalize_inline_markdown(str(text or ""))
    if not src:
        return ""
    src = re.sub(r"\[\d{1,3}(?:\s*[-,\u2013\u2014]\s*\d{1,3})*\]", " ", src)
    src = re.sub(r"\(\s*\d{1,3}(?:\s*[-,\u2013\u2014]\s*\d{1,3})*\s*\)", " ", src)
    src = re.sub(r"(?:see|参见)\s*\[\d{1,3}(?:\s*[-,\u2013\u2014]\s*\d{1,3})*\]", " ", src, flags=re.IGNORECASE)
    src = re.sub(r"\s+", " ", src)
    return src.strip()


def _extract_quoted_spans(text: str, *, min_len: int = 10) -> list[str]:
    src = _strip_provenance_noise_text(text)
    if not src:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for pattern in _QUOTE_PATTERNS:
        for m in pattern.finditer(src):
            item = str(m.group(1) or "").strip()
            if len(item) < max(1, int(min_len)):
                continue
            key = normalize_match_text(item)
            if (not key) or (key in seen):
                continue
            seen.add(key)
            out.append(item[:360])
            if len(out) >= 6:
                return out
    return out


def _longest_quoted_span(text: str, *, min_len: int = 10) -> str:
    spans = _extract_quoted_spans(text, min_len=min_len)
    if not spans:
        return ""
    spans.sort(key=lambda item: len(str(item or "")), reverse=True)
    return str(spans[0] or "").strip()


def _is_heading_like_quote_span(text: str) -> bool:
    raw = _strip_provenance_noise_text(text)
    if not raw:
        return True
    compact = re.sub(r"\s+", " ", raw).strip(" :;,.!?()[]{}\"'“”‘’")
    if not compact:
        return True
    if _QUOTE_HEADING_LIKE_RE.fullmatch(compact):
        return True
    if re.search(r"[。！？!?;；:：]", compact):
        return False
    latin_words = _LATIN_WORD_RE.findall(compact)
    if 0 < len(latin_words) <= 8 and len(compact) <= 80:
        verb_like = re.search(
            r"\b(?:is|are|was|were|be|being|been|can|cannot|could|should|would|will|use|used|"
            r"using|estimate|estimated|show|shown|train|training|feed|feeding|make|making|"
            r"exploit|exploits|provide|providing|compare|comparison)\b",
            compact,
            re.IGNORECASE,
        )
        if not verb_like:
            return True
    if len(compact) <= 28 and not re.search(r"\d", compact):
        return True
    return False


def _is_rhetorical_shell_sentence(text: str) -> bool:
    raw = _strip_provenance_noise_text(text)
    if not raw:
        return True
    if _SHELL_ONLY_RE.match(raw):
        return True
    if _SHELL_PREFIX_RE.match(raw):
        # Consider it a shell sentence only if it does not contain substantive content after a lead-in.
        parts = re.split(r"[:：]", raw, maxsplit=1)
        if len(parts) == 2 and len(parts[1].strip()) >= 24:
            return False
        word_count = len(_LATIN_WORD_RE.findall(raw)) + len(_CJK_WORD_RE.findall(raw))
        if len(raw) >= 60 and word_count >= 12:
            return False
        return True
    if raw.endswith(":") or raw.endswith("："):
        informative_tail = re.sub(r"[:：]\s*$", "", raw).strip()
        if len(informative_tail) <= 32:
            return True
        if re.search(r"(?:说明|表明|意味着|提示|可见|证实)\s*$", informative_tail):
            return True
    return False


def _is_explicit_non_source_segment(text: str) -> bool:
    raw = _strip_provenance_noise_text(text)
    if not raw:
        return False
    low = raw.lower()
    if re.search(
        r"(?i)\b(?:the retrieved (?:context|evidence)|the provided (?:context|evidence)|the discussion section)\b.{0,80}\b(?:does not|is not|not present|missing)\b",
        raw,
    ):
        return True
    if "补充说明" in raw and ("检索片段" in raw or "retrieved context" in low):
        return True
    if re.search(
        r"(?i)\b(?:the authors|the paper)\b.{0,80}\b(?:do not discuss|does not discuss|makes no statement|do not mention|does not mention)\b",
        raw,
    ):
        return True
    for hint in _NON_SOURCE_SEGMENT_HINTS:
        if hint and ((hint in raw) or (hint in low)):
            return True
    return False


def _is_explicit_generic_knowledge_supplement_segment(text: str) -> bool:
    raw = _strip_provenance_noise_text(text)
    if not raw:
        return False
    low = raw.lower()
    # Explicit "generic knowledge / non-retrieved content" supplements should not be treated
    # as source-grounded claims even if we have a concrete block binding.
    if ("通用知识" in raw) or ("非检索片段" in raw) or ("非检索内容" in raw):
        return True
    if ("generic knowledge" in low) or ("non-retrieved" in low) or ("non retrieved" in low):
        return True
    if ("supplementary note" in low) and ("retrieved" in low or "context" in low):
        return True
    return False


def _opens_non_source_scope(text: str) -> bool:
    raw = str(text or "").strip()
    clean = _strip_provenance_noise_text(raw)
    if (not clean) or (not _is_explicit_non_source_segment(raw)):
        return False
    head = clean[:48].lower()
    if clean.endswith(":") or clean.endswith("："):
        return True
    return ("supplement" in head) or ("补充说明" in clean[:24]) or ("说明" in clean[:16])


def _is_non_source_scope_boundary(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    clean = _strip_provenance_noise_text(raw)
    if not clean:
        return False
    if _is_explicit_non_source_segment(raw):
        return False
    if raw.startswith("---"):
        return True
    if re.match(r"^\s{0,3}#{1,6}\s+", raw):
        return True
    return bool(
        re.match(
            r"^\s*(?:结论|依据|边界|限制|下一步|note|notes|boundary|limitations?|conclusion|next steps?)\s*[:：]",
            clean,
            re.IGNORECASE,
        )
    )


def _critical_fact_score(text: str) -> float:
    raw = _strip_provenance_noise_text(text)
    if not raw:
        return 0.0
    score = 0.0
    if len(raw) >= 18:
        score += 0.12
    if len(raw) >= 32:
        score += 0.12
    if len(raw) >= 56:
        score += 0.08
    if re.search(r"\d", raw):
        score += 0.08
    if re.search(r"[A-Z][A-Za-z0-9+-]{1,}", raw):
        score += 0.08
    if has_equation_signal(raw):
        score += 0.14
    if extract_equation_number(raw) > 0:
        score += 0.12
    if _FIGURE_CLAIM_RE.search(raw):
        score += 0.12
    if _CLAIM_EXPERIMENT_HINT_RE.search(raw):
        score += 0.10
    if _CLAIM_METHOD_HINT_RE.search(raw):
        score += 0.08
    if _CRITICAL_FACT_HINT_RE.search(raw):
        score += 0.14
    return float(score)


def _segment_type_from_text(text: str, *, segment_kind: str = "") -> str:
    src = normalize_inline_markdown(str(text or ""))
    if not src:
        return "other"
    head = src[:48]
    kind = str(segment_kind or "").strip().lower()
    if _is_display_formula_segment(src, segment_kind=kind):
        return "equation_explanation"
    if head.startswith("结论") or head.startswith("核心结论"):
        return "claim"
    if head.startswith("依据") or head.startswith("证据") or head.startswith("原文"):
        return "evidence"
    if head.startswith("下一步") or head.startswith("建议") or head.startswith("行动"):
        return "next_step"
    if kind == "list_item":
        return "bullet"
    return "prose"


def _segment_focus_tags(text: str) -> set[str]:
    src = normalize_inline_markdown(str(text or ""))
    if not src:
        return set()
    tags: set[str] = set()
    if _CLAIM_EXPERIMENT_HINT_RE.search(src):
        tags.add("experiment")
    if _CLAIM_METHOD_HINT_RE.search(src):
        tags.add("method")
    if has_equation_signal(src):
        tags.add("formula")
    return tags


def _summary_segment_tags(text: str) -> set[str]:
    src = normalize_inline_markdown(str(text or ""))
    if not src:
        return set()
    tags: set[str] = set()
    if _SUMMARY_NOVELTY_HINT_RE.search(src):
        tags.add("novelty")
    if _SUMMARY_RESULT_HINT_RE.search(src):
        tags.add("result")
    return tags


def _summary_block_adjustment(segment_text: str, block: dict | None) -> float:
    if not isinstance(block, dict):
        return 0.0
    tags = _summary_segment_tags(segment_text)
    if not tags:
        return 0.0
    block_text = normalize_inline_markdown(str(block.get("raw_text") or block.get("text") or ""))
    if not block_text:
        return 0.0
    heading = normalize_match_text(str(block.get("heading_path") or ""))
    kind = str(block.get("kind") or "").strip().lower()
    score = 0.0
    text_has_contribution = bool(_CONTRIBUTION_BLOCK_HINT_RE.search(block_text))
    text_has_result = bool(_RESULT_BLOCK_HINT_RE.search(block_text))
    definition_like = bool(_DEFINITION_LIKE_BLOCK_HINT_RE.search(block_text))
    leadin_only = bool(_CONTRIBUTION_LEADIN_HINT_RE.search(block_text))

    if kind == "heading":
        score -= 0.22
    if kind == "equation":
        score -= 0.36

    if "novelty" in tags:
        if text_has_contribution:
            score += 0.72
            if kind == "list_item":
                score += 0.18
            if "abstract" in heading:
                score += 0.18
            elif "introduction" in heading:
                score += 0.10
        if definition_like:
            score -= 0.88
        if leadin_only:
            score -= 0.14

    if "result" in tags:
        if text_has_result:
            score += 0.58
            if kind == "list_item":
                score += 0.12
            if any(token in heading for token in _EXPERIMENT_HEADING_HINTS):
                score += 0.16
            elif "abstract" in heading:
                score += 0.08
        if definition_like:
            score -= 0.46
        if leadin_only:
            score -= 0.10

    return float(score)


def _is_broad_figure_summary_claim(text: str) -> bool:
    raw = _strip_provenance_noise_text(text)
    if not raw or not _FIGURE_CLAIM_RE.search(raw):
        return False
    low = normalize_inline_markdown(raw).lower()
    figure_number = _extract_figure_number(raw)
    panel_group_count = len(
        re.findall(
            r"\(([a-g](?:\s*[–—-]\s*[a-g]|(?:\s*,\s*[a-g])+){0,1})\)",
            raw,
            flags=re.IGNORECASE,
        )
    )
    if re.search(
        r"^\s*(?:in summary,\s*)?figure\s*\d+\s+(?:demonstrates|shows|establishes|illustrates|summarizes)\b",
        low,
        flags=re.IGNORECASE,
    ):
        return True
    if re.search(r"^\s*in summary,\s*figure\s*\d+\b", low, flags=re.IGNORECASE):
        return True
    if figure_number > 0 and re.search(
        r"\b(?:panel-by-panel walkthrough|walkthrough|all claims are directly supported|supported by the figure caption)\b",
        low,
        flags=re.IGNORECASE,
    ):
        return True
    if figure_number > 0 and re.search(r"\bwalks the reader\b", low, flags=re.IGNORECASE):
        return True
    if figure_number > 0 and panel_group_count >= 2 and re.search(
        r"\b(?:demonstrates|shows|establishes|illustrates|validates|benchmarks|overcomes)\b",
        low,
        flags=re.IGNORECASE,
    ):
        return True
    return False


def _heading_focus_adjustment(segment_text: str, heading_path: str) -> float:
    heading = normalize_match_text(heading_path)
    if not heading:
        return 0.0
    tags = _segment_focus_tags(segment_text)
    generic = any(token in heading for token in _GENERIC_HEADING_HINTS)
    experiment = any(token in heading for token in _EXPERIMENT_HEADING_HINTS)
    method = any(token in heading for token in _METHOD_HEADING_HINTS)
    score = 0.0
    if generic:
        score -= 0.18
        if "abstract" in heading:
            score -= 0.08
        if "related work" in heading or "reference" in heading:
            score -= 0.12
    if "experiment" in tags:
        if experiment:
            score += 0.26
        elif generic:
            score -= 0.14
    if "method" in tags:
        if method:
            score += 0.18
        elif generic and ("experiment" not in tags):
            score -= 0.06
    return score


def _is_generic_heading_path(heading_path: str) -> bool:
    heading = normalize_match_text(heading_path)
    if not heading:
        return False
    return any(token in heading for token in _GENERIC_HEADING_HINTS)


def _best_evidence_quote_match(segment_text: str, block: dict | None) -> tuple[str, float]:
    if not isinstance(block, dict):
        return "", 0.0
    block_text_raw = str(block.get("raw_text") or block.get("text") or "").strip()
    if not block_text_raw:
        return "", 0.0
    block_text = normalize_inline_markdown(block_text_raw)
    if not block_text:
        return "", 0.0
    if has_equation_signal(segment_text) or str(block.get("kind") or "").strip().lower() == "equation":
        snippet = block_text[:320]
        score = _text_token_overlap_score(segment_text, snippet)
        if snippet:
            try:
                score += 0.22 * float(
                    provenance_similarity(
                        normalize_match_text(segment_text)[:420],
                        normalize_match_text(snippet)[:420],
                    )
                )
            except Exception:
                pass
        return snippet, score

    segment_key = normalize_match_text(segment_text)
    best = ""
    best_score = -1.0
    sentences = [s.strip() for s in _SEG_SENT_SPLIT_RE.split(block_text) if str(s).strip()]
    if not sentences:
        sentences = [block_text]
    for sent in sentences[:16]:
        sent_norm = normalize_match_text(sent)
        if not sent_norm:
            continue
        score = 0.0
        if sent_norm == segment_key:
            score += 1.2
        elif segment_key and (segment_key in sent_norm or sent_norm in segment_key):
            score += 0.82
        score += _text_token_overlap_score(segment_text, sent)
        try:
            score += 0.28 * provenance_similarity(segment_key[:420], sent_norm[:420])
        except Exception:
            pass
        if has_equation_signal(sent):
            score += 0.22 * _formula_token_overlap_score(segment_text, sent)
            score += 0.12 * _formula_char_similarity(segment_text, sent)
        if score > best_score:
            best = sent
            best_score = score
    if best and best_score >= 0.16:
        return best[:320], max(0.0, best_score)
    fallback = block_text[:220]
    fallback_score = _text_token_overlap_score(segment_text, fallback)
    try:
        fallback_score += 0.18 * float(
            provenance_similarity(
                normalize_match_text(segment_text)[:420],
                normalize_match_text(fallback)[:420],
            )
        )
    except Exception:
        pass
    return fallback, max(0.0, fallback_score)


def _best_evidence_quote(segment_text: str, block: dict | None) -> str:
    return _best_evidence_quote_match(segment_text, block)[0]


def _expand_match_snippet_hints(text: str, *, max_items: int = 6) -> list[str]:
    raw = str(text or "")
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _push(item: str) -> None:
        clean = normalize_inline_markdown(item)
        if len(clean) < 14:
            return
        key = normalize_match_text(clean)
        if (not key) or (key in seen):
            return
        seen.add(key)
        out.append(clean[:360])

    for line in raw.splitlines():
        stripped = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", str(line or "")).strip()
        if not stripped:
            continue
        clean = normalize_inline_markdown(stripped)
        if len(clean) >= 24:
            _push(stripped)
            if len(out) >= max_items:
                return out

    clean_raw = normalize_inline_markdown(raw)
    if clean_raw:
        for sent in [s.strip() for s in _SEG_SENT_SPLIT_RE.split(clean_raw) if str(s).strip()]:
            if len(sent) < 22:
                continue
            _push(sent)
            if len(out) >= max_items:
                return out
        _push(clean_raw)
    return out[:max_items]


def _block_support_metrics(segment_text: str, block: dict | None) -> dict[str, float | str | bool]:
    if not isinstance(block, dict):
        return {
            "quote": "",
            "quote_score": 0.0,
            "support_score": 0.0,
            "heading_adjust": 0.0,
            "generic_heading": False,
        }
    block_text = normalize_inline_markdown(str(block.get("raw_text") or block.get("text") or ""))
    if not block_text:
        return {
            "quote": "",
            "quote_score": 0.0,
            "support_score": 0.0,
            "heading_adjust": 0.0,
            "generic_heading": False,
        }
    heading_path = str(block.get("heading_path") or "").strip()
    quote, quote_score = _best_evidence_quote_match(segment_text, block)
    block_overlap = _text_token_overlap_score(segment_text, block_text)
    block_ratio = 0.0
    try:
        block_ratio = float(
            provenance_similarity(
                normalize_match_text(segment_text)[:420],
                normalize_match_text(block_text)[:420],
            )
        )
    except Exception:
        block_ratio = 0.0
    support_score = max(quote_score, block_overlap + (0.22 * block_ratio))
    heading_adjust = _heading_focus_adjustment(segment_text, heading_path)
    return {
        "quote": quote,
        "quote_score": float(max(0.0, quote_score)),
        "support_score": float(max(0.0, support_score)),
        "heading_adjust": float(heading_adjust),
        "generic_heading": bool(_is_generic_heading_path(heading_path)),
    }


def _extract_json_object_text(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if text.startswith("{") and text.endswith("}"):
        return text
    m = re.search(r"\{[\s\S]*\}", text)
    return str(m.group(0) or "").strip() if m else ""


def _extract_figure_number(text: str) -> int:
    raw = str(text or "").strip()
    if not raw:
        return 0
    for pat in _FIG_NUMBER_PATTERNS:
        m = pat.search(raw)
        if not m:
            continue
        try:
            n = int(m.group(1))
        except Exception:
            n = 0
        if n > 0:
            return n
    return 0


def _extract_display_formula_snippet(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    m = _DISPLAY_EQ_SEG_RE.search(raw)
    if m:
        return str(m.group(0) or "").strip()[:1200]
    if _EQ_ENV_SEG_RE.search(raw):
        return raw[:1200]
    if "\\[" in raw and "\\]" in raw:
        return raw[:1200]
    return ""


def _strip_inline_formula_delimiters(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    if raw.startswith("$$") and raw.endswith("$$") and len(raw) >= 4:
        raw = raw[2:-2]
    elif raw.startswith("$") and raw.endswith("$") and len(raw) >= 2:
        raw = raw[1:-1]
    elif raw.startswith("\\(") and raw.endswith("\\)") and len(raw) >= 4:
        raw = raw[2:-2]
    raw = re.sub(r"\\tag\{\s*\d{1,4}\s*\}", "", raw)
    return raw.strip()


def _extract_inline_formula_spans(text: str, *, max_items: int = 10) -> list[str]:
    raw = str(text or "")
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _push(item: str) -> None:
        cleaned = _strip_inline_formula_delimiters(item)
        if not cleaned or len(cleaned) < 3 or not has_equation_signal(cleaned):
            return
        key = _normalize_formula_compare_text(cleaned)
        if (not key) or (key in seen):
            return
        seen.add(key)
        out.append(cleaned[:900])

    for pattern in (
        re.compile(r"(?<!\\)(?<!\$)\$(?!\$)(.+?)(?<!\\)\$(?!\$)", re.DOTALL),
        re.compile(r"\\\((.+?)\\\)", re.DOTALL),
    ):
        for match in pattern.finditer(raw):
            _push(str(match.group(1) or ""))
            if len(out) >= max_items:
                return out
    return out


def _inline_formula_value_score(text: str) -> float:
    raw = _strip_inline_formula_delimiters(text)
    if not raw or not has_equation_signal(raw):
        return 0.0
    score = 0.0
    if "=" in raw:
        score += 0.42
    token_count = len(_FORMULA_TOKEN_RE.findall(raw))
    cmd_count = len(_FORMULA_CMD_RE.findall(raw))
    if token_count >= 3:
        score += 0.22
    if token_count >= 6:
        score += 0.16
    if cmd_count >= 1:
        score += 0.18
    if re.search(r"\\(?:int|sum|prod|frac|exp|log|softmax|sigma|mu|theta|phi)\b", raw):
        score += 0.42
    if len(raw) >= 18:
        score += 0.18
    return float(score)


def _pick_primary_inline_formula_span(text: str) -> str:
    spans = _extract_inline_formula_spans(text)
    if not spans:
        return ""
    ranked = sorted(
        spans,
        key=lambda item: (
            -_inline_formula_value_score(item),
            -len(str(item or "")),
        ),
    )
    return str(ranked[0] or "").strip()


def _split_formula_equation_sides(text: str) -> tuple[str, str]:
    raw = _strip_inline_formula_delimiters(text)
    if not raw:
        return "", ""
    parts = re.split(r"(?<![<>!=])=(?![=>])", raw, maxsplit=1)
    if len(parts) != 2:
        return raw, ""
    return str(parts[0] or "").strip(), str(parts[1] or "").strip()


def _best_inline_formula_match(segment: dict | None, block: dict | None) -> tuple[str, float]:
    if not isinstance(segment, dict) or not isinstance(block, dict):
        return "", 0.0
    block_text_raw = str(block.get("raw_text") or block.get("text") or "").strip()
    if not block_text_raw:
        return "", 0.0
    spans = _extract_inline_formula_spans(block_text_raw)
    if not spans:
        return "", 0.0

    segment_formula_raw = str(segment.get("raw_markdown") or segment.get("text") or "")
    formula_src = (
        _extract_display_formula_snippet(segment_formula_raw)
        or _pick_primary_inline_formula_span(segment_formula_raw)
        or str(segment.get("anchor_text") or segment.get("evidence_quote") or segment.get("text") or "").strip()
    )
    formula_src = _strip_inline_formula_delimiters(formula_src)
    if not formula_src or not has_equation_signal(formula_src):
        return "", 0.0

    lhs, rhs = _split_formula_equation_sides(formula_src)
    block_norm = normalize_match_text(normalize_inline_markdown(block_text_raw))
    low_block = block_text_raw.lower()
    best_span = ""
    best_score = 0.0
    for span in spans:
        value_score = _inline_formula_value_score(span)
        if value_score < 0.4:
            continue
        score = 0.0
        score += 0.72 * _formula_token_overlap_score(formula_src, span)
        score += 0.46 * _formula_char_similarity(formula_src, span)
        score += 0.18 * _text_token_overlap_score(formula_src, span)
        if rhs:
            rhs_score = 0.0
            rhs_score += 0.84 * _formula_token_overlap_score(rhs, span)
            rhs_score += 0.58 * _formula_char_similarity(rhs, span)
            rhs_score += 0.16 * _text_token_overlap_score(rhs, span)
            if lhs and normalize_match_text(lhs) and normalize_match_text(lhs) in block_norm:
                rhs_score += 0.24
            score = max(score, rhs_score)
        if "defined as" in low_block or "where " in low_block:
            score += 0.08
        score += min(0.28, value_score * 0.18)
        if score > best_score:
            best_span = span
            best_score = score
    return best_span, float(best_score)


def _select_inline_formula_claim_binding(
    segment: dict | None,
    block_lookup: dict[str, dict] | None = None,
) -> tuple[dict | None, str, float]:
    if not isinstance(segment, dict):
        return None, "", 0.0
    lookup = block_lookup or {}
    blocks = [block for block in lookup.values() if isinstance(block, dict)]
    if not blocks:
        return None, "", 0.0

    current_primary_id = str(segment.get("primary_block_id") or "").strip()
    current_primary = lookup.get(current_primary_id) if current_primary_id else None
    current_heading = normalize_match_text(str((current_primary or {}).get("heading_path") or segment.get("primary_heading_path") or ""))
    try:
        current_order = int((current_primary or {}).get("order_index") or 0)
    except Exception:
        current_order = 0
    segment_formula_raw = str(segment.get("raw_markdown") or segment.get("text") or "")
    formula_src = (
        _extract_display_formula_snippet(segment_formula_raw)
        or _pick_primary_inline_formula_span(segment_formula_raw)
        or str(segment.get("anchor_text") or segment.get("evidence_quote") or segment.get("text") or "").strip()
    )
    formula_src = _strip_inline_formula_delimiters(formula_src)
    lhs, rhs = _split_formula_equation_sides(formula_src)
    formula_src_norm = _normalize_formula_compare_text(formula_src)
    rhs_norm = _normalize_formula_compare_text(rhs)

    best_block: dict | None = None
    best_span = ""
    best_score = 0.0
    for block in blocks:
        block_text_raw = str(block.get("raw_text") or block.get("text") or "").strip()
        if not block_text_raw or not has_equation_signal(block_text_raw):
            continue
        if _is_display_formula_segment(block_text_raw, segment_kind=str(block.get("kind") or "")):
            continue
        block_id = str(block.get("block_id") or "").strip()
        if not block_id:
            continue
        span, score = _best_inline_formula_match(segment, block)
        if not span:
            continue
        span_norm = _normalize_formula_compare_text(span)
        exactish = bool(
            span_norm
            and (
                (formula_src_norm and (formula_src_norm == span_norm or formula_src_norm in span_norm or span_norm in formula_src_norm))
                or (rhs_norm and (rhs_norm == span_norm or rhs_norm in span_norm or span_norm in rhs_norm))
            )
        )
        if not exactish:
            continue
        block_heading = normalize_match_text(str(block.get("heading_path") or ""))
        try:
            block_order = int(block.get("order_index") or 0)
        except Exception:
            block_order = 0
        if current_heading and block_heading and block_heading == current_heading:
            score += 0.14
        if current_order > 0 and block_order > 0:
            distance = abs(block_order - current_order)
            score += max(0.0, 0.24 - min(distance, 5) * 0.05)
            if block_order > current_order and distance <= 2:
                score += 0.06
        if score > best_score:
            best_block = block
            best_span = span
            best_score = score
    if best_block is None or best_score < 0.56:
        return None, "", 0.0
    return best_block, best_span, float(best_score)


def _is_formula_claim_source_grounded(segment: dict | None, primary_block: dict | None) -> bool:
    if not isinstance(segment, dict):
        return False
    formula_src = _extract_display_formula_snippet(str(segment.get("raw_markdown") or segment.get("text") or ""))
    if not formula_src:
        return True
    support_formula = (
        _extract_display_formula_snippet(str((primary_block or {}).get("raw_text") or (primary_block or {}).get("text") or ""))
        or _extract_display_formula_snippet(str(segment.get("evidence_quote") or ""))
        or str(segment.get("evidence_quote") or "").strip()
    )
    if not support_formula or not has_equation_signal(support_formula):
        return False
    if normalize_match_text(formula_src) == normalize_match_text(support_formula):
        return True
    formula_tok = _formula_token_overlap_score(formula_src, support_formula)
    formula_char = _formula_char_similarity(formula_src, support_formula)
    formula_text = _text_token_overlap_score(formula_src, support_formula)
    if formula_tok >= 0.84 and formula_char >= 0.78:
        return True
    if formula_char >= 0.88 and formula_text >= 0.76:
        return True
    return False


def _formula_claim_alignment_score(segment: dict | None, primary_block: dict | None) -> float:
    if not isinstance(segment, dict) or not isinstance(primary_block, dict):
        return 0.0
    formula_src = _extract_display_formula_snippet(str(segment.get("raw_markdown") or segment.get("text") or ""))
    support_formula = _extract_display_formula_snippet(
        str(primary_block.get("raw_text") or primary_block.get("text") or "")
    )
    if (not formula_src) or (not support_formula):
        return 0.0
    score = 0.0
    if normalize_match_text(formula_src) == normalize_match_text(support_formula):
        score += 0.9
    score += 0.94 * _formula_token_overlap_score(formula_src, support_formula)
    score += 0.78 * _formula_char_similarity(formula_src, support_formula)
    score += 0.18 * _text_token_overlap_score(formula_src, support_formula)
    try:
        seg_eq = int(segment.get("equation_number") or 0)
    except Exception:
        seg_eq = 0
    try:
        block_eq = int(primary_block.get("number") or 0)
    except Exception:
        block_eq = 0
    if seg_eq > 0 and block_eq > 0 and seg_eq == block_eq:
        score += 0.72
    return float(score)


def _formula_anchor_text(raw_markdown: str, segment_text: str, primary_block: dict | None) -> str:
    raw = str(raw_markdown or "").strip()
    seg = str(segment_text or "").strip()
    if raw:
        m = _DISPLAY_EQ_SEG_RE.search(raw)
        if m:
            return str(m.group(0) or "").strip()[:900]
        if _EQ_ENV_SEG_RE.search(raw):
            return raw[:900]
    if isinstance(primary_block, dict):
        block_text = str(primary_block.get("raw_text") or primary_block.get("text") or "").strip()
        if block_text:
            return block_text[:900]
    return seg[:900]


def _is_provenance_formula_block(block: dict | None) -> bool:
    if not isinstance(block, dict):
        return False
    kind = str(block.get("kind") or "").strip().lower()
    text = str(block.get("text") or block.get("raw_text") or "")
    if kind == "equation":
        return True
    if "$$" in text or "\\begin{equation" in text.lower():
        return True
    if has_equation_signal(text) and ("=" in text or "\\tag{" in text.lower()):
        return True
    return False


def _select_equation_index_binding(
    segment: dict | None,
    *,
    block_lookup: dict[str, dict] | None = None,
    equation_index_rows: list[dict] | None = None,
) -> tuple[dict | None, float]:
    if not isinstance(segment, dict):
        return None, 0.0
    lookup = block_lookup or {}
    rows = list(equation_index_rows or [])
    if (not lookup) or (not rows):
        return None, 0.0

    try:
        equation_number = int(segment.get("equation_number") or 0)
    except Exception:
        equation_number = 0
    raw_markdown = str(segment.get("raw_markdown") or segment.get("text") or "").strip()
    if equation_number <= 0:
        equation_number = extract_equation_number(raw_markdown) if has_equation_signal(raw_markdown) else 0
    if equation_number <= 0:
        return None, 0.0

    formula_text = _extract_display_formula_snippet(raw_markdown)
    if not formula_text:
        formula_text = _formula_anchor_text(
            raw_markdown,
            str(segment.get("text") or "").strip(),
            lookup.get(str(segment.get("primary_block_id") or "").strip()),
        )

    current_primary_id = str(segment.get("primary_block_id") or "").strip()
    best_block: dict | None = None
    best_score = float("-inf")
    best_formula_tok = 0.0
    best_formula_char = 0.0

    for raw in rows:
        if not isinstance(raw, dict):
            continue
        try:
            entry_number = int(raw.get("equation_number") or 0)
        except Exception:
            entry_number = 0
        if entry_number != int(equation_number):
            continue
        block_id = str(raw.get("block_id") or "").strip()
        if (not block_id) or (block_id not in lookup):
            continue
        block = lookup.get(block_id)
        if not _is_provenance_formula_block(block):
            continue
        equation_markdown = str(raw.get("equation_markdown") or raw.get("normalized_tex") or "").strip()
        formula_tok = _formula_token_overlap_score(formula_text, equation_markdown) if equation_markdown else 0.0
        formula_char = _formula_char_similarity(formula_text, equation_markdown) if equation_markdown else 0.0
        heading_low = str(raw.get("heading_path") or "").strip().lower()
        score = 12.0
        if str(raw.get("anchor_id") or "").strip():
            score += 0.6
        if current_primary_id and current_primary_id == block_id:
            score += 0.3
        if equation_markdown:
            score += 1.8 * formula_tok
            score += 1.2 * formula_char
        if any(token in heading_low for token in ("method", "background", "equation", "formula", "derivation")):
            score += 0.4
        if score > best_score:
            best_score = score
            best_block = dict(block or {})
            best_formula_tok = float(formula_tok)
            best_formula_char = float(formula_char)

    if best_block is None:
        return None, 0.0
    if formula_text and best_formula_tok < 0.12 and best_formula_char < 0.28:
        return None, 0.0
    return best_block, float(best_score)


def _dedupe_str_items(items: list[object] | tuple[object, ...] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in list(items or []):
        text = str(item or "").strip()
        if (not text) or (text in seen):
            continue
        seen.add(text)
        out.append(text)
    return out


_CLAIM_GROUP_SECTION_BOUNDARY_RE = re.compile(
    r"^(?:conclusion|core conclusion|evidence|original text|next steps?|suggestions?|risks?|limits?|"
    r"\u7ed3\u8bba|\u6838\u5fc3\u7ed3\u8bba|\u4f9d\u636e|\u8bc1\u636e|\u539f\u6587|\u4e0b\u4e00\u6b65|"
    r"\u5efa\u8bae|\u98ce\u9669|\u9650\u5236)\s*[:\uFF1A]?",
    flags=re.IGNORECASE,
)
_CLAIM_GROUP_LEAD_TAIL_RE = re.compile(
    r"(?:below|include|includes|including|consists? of|steps?|pipeline|shows?|indicates?|therefore|"
    r"\u5982\u4e0b|\u5305\u62ec|\u5206\u4e3a|\u6b65\u9aa4|\u6d41\u7a0b|\u8868\u660e|\u8bf4\u660e|\u53ef\u89c1|\u56e0\u6b64)$",
    flags=re.IGNORECASE,
)
_CLAIM_GROUP_CORE_HINT_RE = re.compile(
    r"(\b(?:gt|ground[ -]?truth|pose|camera|train|training|input|output|pipeline|rendering|volume)\b|"
    r"\u4f7f\u7528|\u91c7\u7528|\u8f93\u5165|\u8f93\u51fa|\u6062\u590d|\u91cd\u5efa|\u4f30\u8ba1|"
    r"\u56fa\u5b9a|\u8bad\u7ec3|\u751f\u6210|\u8868\u5f81|\u6f14\u7ece|\u7ea6\u675f|\u5bf9\u6bd4|"
    r"\u5229\u7528|\u5148\u7528|\u518d\u5c06|\u6765\u81ea|\u5bf9\u5e94)",
    flags=re.IGNORECASE,
)


def _score_claim_group_content_core(
    text: str,
    *,
    segment_kind: str = "",
    segment_type: str = "",
    evidence_mode: str = "",
) -> float:
    raw = _strip_provenance_noise_text(text).replace("\n", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return 0.0
    if _is_rhetorical_shell_sentence(raw):
        return 0.04

    score = 0.18
    length = len(raw)
    if length >= 18:
        score += 0.12
    if length >= 28:
        score += 0.12
    if length >= 46:
        score += 0.08
    if re.search(r"[\"'`\u2018\u2019\u201c\u201d]", raw):
        score += 0.12
    if re.search(r"[()\uFF08\uFF09=]", raw):
        score += 0.08
    if re.search(r"\d", raw):
        score += 0.08
    if re.search(r"[A-Z][A-Za-z0-9+\-]{1,}", raw):
        score += 0.08
    if _CLAIM_GROUP_CORE_HINT_RE.search(raw):
        score += 0.12

    kind = str(segment_kind or "").strip().lower()
    seg_type = str(segment_type or "").strip().lower()
    mode = str(evidence_mode or "").strip().lower()
    if kind == "list_item":
        score += 0.08
    if seg_type in {"bullet", "evidence", "equation_explanation"}:
        score += 0.08
    if mode == "direct":
        score += 0.06
    if re.search(r"[:\uFF1A]$", raw):
        score -= 0.18
    return max(0.0, min(1.2, float(score)))


def _is_likely_claim_group_lead(text: str, *, segment_kind: str = "", segment_type: str = "") -> bool:
    raw = _strip_provenance_noise_text(text).replace("\n", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return False
    if _is_rhetorical_shell_sentence(raw):
        return True
    if re.search(r"[:\uFF1A]$", raw):
        return True
    kind = str(segment_kind or "").strip().lower()
    seg_type = str(segment_type or "").strip().lower()
    if kind == "list_item" or seg_type == "bullet":
        return bool(_CLAIM_GROUP_LEAD_TAIL_RE.search(raw))
    return False


def _is_label_only_list_item(text: str, *, segment_kind: str = "") -> bool:
    kind = str(segment_kind or "").strip().lower()
    if kind != "list_item":
        return False
    raw = _strip_provenance_noise_text(text).replace("\n", " ")
    raw = normalize_inline_markdown(raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw or not re.search(r"[:\uFF1A]\s*$", raw):
        return False
    label = re.sub(r"[:\uFF1A]\s*$", "", raw).strip(" -*\u2022")
    if not label:
        return True
    latin_words = _LATIN_WORD_RE.findall(label)
    cjk_terms = _CJK_WORD_RE.findall(label)
    has_sentence_verb = bool(
        re.search(
            r"\b(?:is|are|was|were|has|have|shows?|indicates?|means?|provides?|uses?|including|"
            r"achieves?|requires?)\b|"
            r"\u662f|\u4e3a|\u6709|\u8868\u660e|\u8bf4\u660e|\u5305\u62ec|\u91c7\u7528|\u4f7f\u7528|\u9700\u8981",
            label,
            flags=re.IGNORECASE,
        )
    )
    if has_sentence_verb:
        return False
    return len(label) <= 96 and len(latin_words) <= 10 and len(cjk_terms) <= 14


def _is_likely_claim_group_boundary(segment: dict | None) -> bool:
    if not isinstance(segment, dict):
        return True
    seg_type = str(segment.get("segment_type") or "").strip().lower()
    if seg_type in {"claim", "next_step"}:
        return True
    text = _strip_provenance_noise_text(str(segment.get("text") or ""))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return True
    return bool(_CLAIM_GROUP_SECTION_BOUNDARY_RE.search(text))


def _pick_claim_group_target_segment(
    segments: list[dict],
    start_index: int,
) -> tuple[dict, int] | None:
    if start_index < 0 or start_index >= len(segments):
        return None
    current = segments[start_index]
    if not isinstance(current, dict):
        return None
    current_text = str(current.get("text") or "").strip()
    current_score = _score_claim_group_content_core(
        current_text,
        segment_kind=str(current.get("kind") or ""),
        segment_type=str(current.get("segment_type") or ""),
        evidence_mode=str(current.get("evidence_mode") or ""),
    )
    promote = _is_likely_claim_group_lead(
        current_text,
        segment_kind=str(current.get("kind") or ""),
        segment_type=str(current.get("segment_type") or ""),
    ) or current_score < 0.42
    if (not promote) and current_score >= 0.5:
        return current, 0

    best_segment: dict | None = None
    best_distance = 0
    best_score = -1.0
    upper = min(len(segments), start_index + 5)
    for idx in range(start_index + 1, upper):
        candidate = segments[idx]
        if not isinstance(candidate, dict):
            continue
        if idx > (start_index + 1) and _is_likely_claim_group_boundary(candidate):
            break
        if str(candidate.get("segment_type") or "").strip().lower() == "next_step":
            break
        if str(candidate.get("evidence_mode") or "").strip().lower() != "direct":
            continue
        candidate_text = str(candidate.get("text") or "").strip()
        if (not candidate_text) or _is_rhetorical_shell_sentence(candidate_text):
            continue
        candidate_score = _score_claim_group_content_core(
            candidate_text,
            segment_kind=str(candidate.get("kind") or ""),
            segment_type=str(candidate.get("segment_type") or ""),
            evidence_mode=str(candidate.get("evidence_mode") or ""),
        )
        if candidate_score < 0.46:
            continue
        distance = idx - start_index
        total = candidate_score - max(0, distance - 1) * 0.12
        if str(candidate.get("kind") or "").strip().lower() == "list_item":
            total += 0.06
        if str(candidate.get("evidence_mode") or "").strip().lower() == "direct":
            total += 0.04
        if str(candidate.get("segment_type") or "").strip().lower() == "bullet":
            total += 0.04
        if (best_segment is None) or (total > best_score):
            best_segment = candidate
            best_distance = distance
            best_score = total

    if best_segment is not None:
        return best_segment, best_distance
    if current_score >= 0.5 and not _is_likely_claim_group_lead(
        current_text,
        segment_kind=str(current.get("kind") or ""),
        segment_type=str(current.get("segment_type") or ""),
    ):
        return current, 0
    return None


def _assign_claim_group_targets(segments: list[dict]) -> list[dict]:
    out: list[dict] = []
    for idx, seg0 in enumerate(list(segments or [])):
        if not isinstance(seg0, dict):
            continue
        seg = dict(seg0)
        segment_id = str(seg.get("segment_id") or "").strip() or f"seg_{idx + 1}"
        claim_type = str(seg.get("claim_type") or "").strip().lower()
        locate_policy = str(seg.get("locate_policy") or "").strip().lower()
        evidence_mode = str(seg.get("evidence_mode") or "").strip().lower()
        block_ids = _dedupe_str_items(
            [seg.get("primary_block_id")]
            + list(seg.get("support_block_ids") or [])
            + list(seg.get("evidence_block_ids") or [])
        )
        keep_self_target = bool(seg.get("must_locate")) or claim_type in {
            "quote_claim",
            "blockquote_claim",
            "formula_claim",
            "inline_formula_claim",
            "equation_explanation_claim",
            "figure_claim",
        }
        target: tuple[dict, int] | None = None
        if keep_self_target:
            target = (seg, 0)
        elif evidence_mode == "direct" and locate_policy != "hidden" and block_ids:
            target = _pick_claim_group_target_segment(segments, idx)
        if target is None:
            target = (seg, 0)
        target_seg, distance = target
        target_segment_id = str(target_seg.get("segment_id") or "").strip() or segment_id
        seg["claim_group_target_segment_id"] = target_segment_id
        seg["claim_group_target_distance"] = int(max(0, distance))
        lead_text = _strip_provenance_noise_text(str(seg.get("text") or ""))
        lead_text = re.sub(r"\s+", " ", lead_text).strip()
        if distance > 0 and lead_text:
            seg["claim_group_lead_text"] = lead_text[:600]
            if not str(seg.get("claim_group_kind") or "").strip():
                seg["claim_group_kind"] = "content_core_bundle"
            if not str(seg.get("claim_group_id") or "").strip():
                seg["claim_group_id"] = f"content_core_bundle:{target_segment_id}"
        else:
            seg["claim_group_lead_text"] = ""
        out.append(seg)
    return out


def _segment_claim_meta(
    *,
    segment_text: str,
    raw_markdown: str,
    segment_kind: str,
    evidence_mode: str,
    primary_block: dict | None,
    evidence_quote: str,
    mapping_quality: float,
) -> dict[str, object]:
    del mapping_quality
    seg_text = _strip_provenance_noise_text(segment_text)
    raw_md = str(raw_markdown or "").strip()
    kind = str(segment_kind or "").strip().lower()
    mode = str(evidence_mode or "").strip().lower()
    quote_spans = _extract_quoted_spans(raw_md or seg_text, min_len=10)
    quote_anchor = _longest_quoted_span(raw_md or seg_text, min_len=10)
    heading_like_quote = bool(quote_anchor) and _is_heading_like_quote_span(quote_anchor)
    anchor_text = ""
    anchor_kind = ""
    claim_type = "critical_fact_claim"
    label_only_list_item = _is_label_only_list_item(seg_text, segment_kind=kind)
    explicit_non_source = _is_explicit_non_source_segment(raw_md or seg_text)
    explicit_generic_supplement = explicit_non_source and _is_explicit_generic_knowledge_supplement_segment(raw_md or seg_text)
    eq_number = extract_equation_number(raw_md or seg_text) if has_equation_signal(raw_md or seg_text) else 0
    figure_number = _extract_figure_number(raw_md or seg_text) if _FIGURE_CLAIM_RE.search(raw_md or seg_text) else 0
    # Panel letters (a/b/c...) should be detected early so other heuristics (like broad-figure-summary)
    # cannot accidentally downgrade explicit panel claims to shell/evidence_note.
    panel_letters: list[str] = []
    if (str((primary_block or {}).get("kind") or "").strip().lower() == "figure") or figure_number > 0:
        # Lazy import to avoid circular imports (focus <-> prompting <-> provenance).
        try:
            from kb.paper_guide_focus import _extract_caption_panel_letters  # type: ignore
        except Exception:
            _extract_caption_panel_letters = None  # type: ignore
        panel_letters = sorted(
            {
                str(ch or "").strip().lower()
                for ch in (_extract_caption_panel_letters or (lambda _t: set()))(
                    "\n".join([str(seg_text or ""), str(raw_md or ""), str(evidence_quote or "")])
                )
                if str(ch or "").strip()
            }
        )
    broad_figure_summary = bool(
        (str((primary_block or {}).get("kind") or "").strip().lower() == "figure" or figure_number > 0)
        and (not panel_letters)
        and _is_broad_figure_summary_claim(raw_md or seg_text)
    )
    primary_kind = str((primary_block or {}).get("kind") or "").strip().lower()
    primary_inline_formula = _pick_primary_inline_formula_span(raw_md or seg_text)
    inline_formula_dominant = False
    if primary_inline_formula and not _DISPLAY_EQ_SEG_RE.search(raw_md) and not _EQ_ENV_SEG_RE.search(raw_md):
        outer_text = re.sub(r"(?<!\\)(?<!\$)\$(?!\$).+?(?<!\\)\$(?!\$)", " ", raw_md or seg_text, flags=re.DOTALL)
        outer_text = re.sub(r"\\\(.+?\\\)", " ", outer_text, flags=re.DOTALL)
        outer_clean = normalize_inline_markdown(outer_text).strip()
        formula_clean = normalize_inline_markdown(primary_inline_formula).strip()
        inline_formula_dominant = bool(
            formula_clean
            and (
                kind == "blockquote"
                or len(formula_clean) >= max(16, int(len(_strip_provenance_noise_text(raw_md or seg_text)) * 0.38))
                or len(outer_clean) <= 40
            )
            and _inline_formula_value_score(primary_inline_formula) >= 0.72
        )

    if label_only_list_item:
        claim_type = "shell_sentence"
        anchor_kind = ""
        anchor_text = ""
    elif explicit_non_source:
        if explicit_generic_supplement:
            claim_type = "shell_sentence"
            anchor_kind = ""
            anchor_text = ""
        # Conservative statements ("not stated in retrieved context") can still be grounded to a concrete block.
        # When we have a direct binding, expose it as an evidence note so the UI can locate the inspected context.
        elif mode == "direct" and str((primary_block or {}).get("block_id") or "").strip():
            claim_type = "evidence_note_claim"
            anchor_kind = "sentence"
            anchor_text = str(evidence_quote or seg_text).strip()[:320]
        else:
            claim_type = "shell_sentence"
            anchor_kind = ""
            anchor_text = ""
    elif broad_figure_summary:
        # Broad "walkthrough" / panel-by-panel summaries should not be force-grounded
        # to a single figure block for locate jumps.
        claim_type = "shell_sentence"
        anchor_kind = ""
        anchor_text = ""
    elif inline_formula_dominant:
        claim_type = "inline_formula_claim"
        anchor_kind = "inline_formula"
        anchor_text = primary_inline_formula[:900]
    elif _is_display_formula_segment(raw_md or seg_text, segment_kind=kind):
        claim_type = "formula_claim"
        anchor_kind = "equation"
        anchor_text = _formula_anchor_text(raw_md, seg_text, primary_block)
    elif primary_kind == "figure" or figure_number > 0:
        if figure_number > 0 and panel_letters:
            claim_type = "figure_panel"
            # Panel claims should stay must-locate and should not be downgraded to evidence_note_claim.
            explicit_non_source = False
        else:
            claim_type = "figure_claim"
        anchor_kind = "figure"
        figure_anchor = str(evidence_quote or seg_text or raw_md).strip()
        if claim_type == "figure_panel" and figure_number > 0:
            figure_anchor = f"Figure {int(figure_number)} panel ({panel_letters[0]}). {figure_anchor}".strip()
        elif figure_number > 0 and not re.search(
            rf"(?:\bfig(?:ure)?\.?\s*{int(figure_number)}\b|图\s*{int(figure_number)}\b|第\s*{int(figure_number)}\s*张图)",
            figure_anchor,
            re.IGNORECASE,
        ):
            figure_anchor = f"Figure {int(figure_number)}. {figure_anchor}".strip()
        anchor_text = figure_anchor[:480]
        # Note: support_slot_* fields are attached later when constructing the final segment dict.
    elif kind == "blockquote":
        claim_type = "blockquote_claim"
        anchor_kind = "blockquote"
        anchor_text = str(evidence_quote or seg_text).strip()[:600]
    elif quote_spans and (not heading_like_quote):
        claim_type = "quote_claim"
        anchor_kind = "quote"
        anchor_text = quote_anchor[:600]
    elif heading_like_quote:
        claim_type = "shell_sentence"
        anchor_kind = ""
        anchor_text = ""
    elif _is_rhetorical_shell_sentence(seg_text):
        claim_type = "shell_sentence"
        anchor_kind = ""
        anchor_text = ""
    else:
        claim_type = "critical_fact_claim"
        anchor_kind = "sentence"
        anchor_text = str(evidence_quote or seg_text).strip()[:320]

    has_identity = bool(str((primary_block or {}).get("block_id") or "").strip()) and bool(
        str(anchor_kind or "").strip()
    ) and bool(str(anchor_text or evidence_quote or "").strip())
    must_locate = bool(
        mode == "direct"
        and has_identity
        and (
            claim_type
            in {
                "quote_claim",
                "blockquote_claim",
                "formula_claim",
                "inline_formula_claim",
                "figure_claim",
                "figure_panel",
            }
            or (
                claim_type == "critical_fact_claim"
                and _critical_fact_score(anchor_text or seg_text) >= 0.34
                and (len(str(anchor_text or "").strip()) >= 14)
            )
        )
    )
    if claim_type == "shell_sentence":
        must_locate = False
        # For segments that are still grounded to a concrete source block (direct evidence), allow them to surface
        # as an optional "evidence note" so the UI can offer a locate jump even when the answer is conservative.
        if mode == "direct" and has_identity and (not broad_figure_summary) and (not explicit_non_source) and (not label_only_list_item):
            claim_type = "evidence_note_claim"
            if not str(anchor_kind or "").strip():
                anchor_kind = "sentence"
            if not str(anchor_text or "").strip():
                anchor_text = str(evidence_quote or seg_text).strip()[:320]
    if claim_type == "formula_claim" and eq_number <= 0:
        try:
            eq_number = int((primary_block or {}).get("number") or 0)
        except Exception:
            eq_number = 0
    return {
        "claim_type": claim_type,
        "must_locate": bool(must_locate),
        "anchor_kind": anchor_kind,
        "anchor_text": str(anchor_text or "").strip(),
        "equation_number": int(eq_number or 0),
        "figure_number": int(figure_number or 0),
        "panel_letters": list(panel_letters) if (claim_type == "figure_panel" and figure_number > 0 and panel_letters) else [],
        "quote_spans": quote_spans,
    }


def _equation_explanation_score(
    *,
    segment_text: str,
    raw_markdown: str,
    formula_text: str,
    equation_number: int = 0,
    source_distance: int = 0,
) -> float:
    raw = _strip_provenance_noise_text(raw_markdown or segment_text)
    if not raw:
        return 0.0
    if _is_rhetorical_shell_sentence(raw):
        return 0.0
    score = 0.0
    if _EQUATION_EXPLANATION_PREFIX_RE.search(raw):
        score += 0.6
    if _EQUATION_EXPLANATION_HINT_RE.search(raw):
        score += 0.42
    if has_equation_signal(raw) and not _is_display_formula_segment(raw):
        score += 0.22
    if int(equation_number or 0) > 0:
        raw_eq = extract_equation_number(raw)
        if raw_eq > 0 and raw_eq == int(equation_number):
            score += 0.5
    score += 0.58 * _formula_token_overlap_score(raw, formula_text)
    score += 0.24 * _formula_char_similarity(raw, formula_text)
    score += 0.16 * _text_token_overlap_score(raw, formula_text)
    if int(source_distance or 0) == 1:
        score += 0.14
    elif int(source_distance or 0) == 2:
        score += 0.06
    return float(score)


def _figure_block_number(block: dict | None) -> int:
    if not isinstance(block, dict):
        return 0
    try:
        n = int(block.get("number") or 0)
    except Exception:
        n = 0
    if n > 0:
        return int(n)
    return _extract_figure_number(str(block.get("raw_text") or block.get("text") or ""))


def _select_figure_index_entry(
    entries: list[dict] | None,
    *,
    figure_number: int,
    figure_scope: str = "main",
    lookup: dict[str, dict] | None = None,
    current_primary_id: str = "",
) -> dict:
    if int(figure_number or 0) <= 0:
        return {}
    block_lookup = lookup or {}
    best: dict = {}
    best_score = float("-inf")
    for raw in filter_figure_index_rows(
        entries,
        figure_number=figure_number,
        figure_scope=figure_scope,
    ):
        if not isinstance(raw, dict):
            continue
        try:
            entry_number = int(raw.get("paper_figure_number") or raw.get("fig_no") or 0)
        except Exception:
            entry_number = 0
        if entry_number != int(figure_number):
            continue
        figure_block_id = str(raw.get("figure_block_id") or "").strip()
        caption_block_id = str(raw.get("caption_block_id") or "").strip()
        score = 12.0
        if figure_block_id and figure_block_id in block_lookup:
            score += 4.0
        if caption_block_id and caption_block_id in block_lookup:
            score += 8.0
        if current_primary_id and current_primary_id in {figure_block_id, caption_block_id}:
            score += 1.2
        if str(raw.get("heading_path") or "").strip():
            score += 1.0
        if str(raw.get("locate_anchor") or raw.get("caption") or "").strip():
            score += 1.0
        if score > best_score:
            best_score = score
            best = dict(raw)
    return best


def _select_figure_claim_binding(
    segment: dict | None,
    block_lookup: dict[str, dict] | None = None,
    *,
    figure_index_rows: list[dict] | None = None,
) -> tuple[dict | None, dict | None]:
    if not isinstance(segment, dict):
        return None, None
    lookup = block_lookup or {}
    blocks = [block for block in lookup.values() if isinstance(block, dict)]
    if not blocks:
        return None, None

    raw = " ".join(
        [
            str(segment.get("anchor_text") or ""),
            str(segment.get("evidence_quote") or ""),
            str(segment.get("raw_markdown") or segment.get("text") or ""),
        ]
    ).strip()
    try:
        figure_number = int(segment.get("paper_figure_number") or segment.get("anchor_target_number") or 0)
    except Exception:
        figure_number = 0
    if figure_number <= 0:
        figure_number = _extract_figure_number(raw)
    current_primary_id = str(segment.get("primary_block_id") or "").strip()
    current_primary = lookup.get(current_primary_id) or {}
    if figure_number <= 0:
        figure_number = _figure_block_number(current_primary)
    if figure_number <= 0:
        return None, None
    figure_scope = normalize_figure_scope(
        segment.get("figure_scope")
        or segment.get("support_slot_figure_scope")
        or segment.get("anchor_target_scope")
    ) or extract_figure_scope_from_text(raw, default_main=True)

    def _order_of(block: dict | None) -> int:
        if not isinstance(block, dict):
            return 0
        try:
            order = int(block.get("order_index") or 0)
        except Exception:
            order = 0
        if order > 0:
            return order
        try:
            line_start = int(block.get("line_start") or 0)
        except Exception:
            line_start = 0
        return max(0, line_start)

    def _caption_score(block: dict | None, figure_order: int, *, figure_id: str = "", figure_block_id: str = "") -> float:
        if not isinstance(block, dict):
            return -1.0
        text = str(block.get("raw_text") or block.get("text") or "").strip()
        block_figure_id = str(block.get("figure_id") or "").strip()
        if _extract_figure_number(text) != figure_number and (not figure_id or block_figure_id != figure_id):
            return -1.0
        score = 0.0
        if figure_id and block_figure_id == figure_id:
            score += 1.8
        if figure_block_id and str(block.get("linked_figure_block_id") or "").strip() == figure_block_id:
            score += 1.1
        if str(block.get("figure_role") or "").strip().lower() == "caption":
            score += 0.72
        if re.match(rf"^\s*(?:fig(?:ure)?\.?\s*{figure_number}\b|图\s*{figure_number}\b)", text, re.IGNORECASE):
            score += 1.3
        if "single snapshot compressed image" in text.lower():
            score += 0.22
        order = _order_of(block)
        if figure_order > 0 and order > 0:
            dist = abs(order - figure_order)
            if dist == 1:
                score += 0.42
            elif dist == 0:
                score += 0.28
            else:
                score += max(0.0, 0.18 - (0.04 * float(dist)))
        return score

    figure_blocks = [
        block
        for block in blocks
        if str(block.get("kind") or "").strip().lower() == "figure"
        and _figure_block_number(block) == figure_number
    ]
    figure_blocks = filter_figure_index_rows(
        figure_blocks,
        figure_number=figure_number,
        figure_scope=figure_scope,
    )
    indexed_entry = _select_figure_index_entry(
        figure_index_rows,
        figure_number=figure_number,
        figure_scope=figure_scope,
        lookup=lookup,
        current_primary_id=current_primary_id,
    )
    figure_block: dict | None = None
    indexed_figure_block_id = str(indexed_entry.get("figure_block_id") or "").strip()
    if indexed_figure_block_id:
        indexed_figure_block = lookup.get(indexed_figure_block_id)
        if isinstance(indexed_figure_block, dict):
            figure_block = indexed_figure_block
    if figure_blocks:
        figure_blocks.sort(
            key=lambda block: (
                0 if str(block.get("block_id") or "").strip() == current_primary_id else 1,
                _order_of(block) if _order_of(block) > 0 else 10**9,
                str(block.get("block_id") or ""),
            )
        )
        if figure_block is None:
            figure_block = figure_blocks[0]

    figure_order = _order_of(figure_block or current_primary)
    figure_identity = str(indexed_entry.get("figure_id") or (figure_block or current_primary).get("figure_id") or "").strip()
    figure_block_id = str((figure_block or {}).get("block_id") or "").strip()
    caption_candidates = [
        block
        for block in blocks
        if str(block.get("kind") or "").strip().lower() in {"paragraph", "list_item", "blockquote"}
        and (
            _extract_figure_number(str(block.get("raw_text") or block.get("text") or "")) == figure_number
            or (figure_identity and str(block.get("figure_id") or "").strip() == figure_identity)
        )
    ]
    caption_candidates = filter_figure_index_rows(
        [
            {
                **block,
                "paper_figure_number": int(block.get("paper_figure_number") or figure_number),
                "figure_scope": normalize_figure_scope(block.get("figure_scope"))
                or extract_figure_scope_from_text(str(block.get("raw_text") or block.get("text") or "")),
            }
            for block in caption_candidates
        ],
        figure_number=figure_number,
        figure_scope=figure_scope,
    )
    caption_block: dict | None = None
    indexed_caption_block_id = str(indexed_entry.get("caption_block_id") or "").strip()
    if indexed_caption_block_id:
        indexed_caption_block = lookup.get(indexed_caption_block_id)
        if isinstance(indexed_caption_block, dict):
            caption_block = indexed_caption_block
    if caption_candidates:
        caption_candidates.sort(
            key=lambda block: (
                -_caption_score(block, figure_order, figure_id=figure_identity, figure_block_id=figure_block_id),
                _order_of(block) if _order_of(block) > 0 else 10**9,
                str(block.get("block_id") or ""),
            )
        )
        if caption_block is None:
            caption_block = caption_candidates[0]
            if _caption_score(caption_block, figure_order, figure_id=figure_identity, figure_block_id=figure_block_id) < 0.18:
                caption_block = None

    return figure_block, caption_block


def _quote_excerpt_fragments(text: str) -> list[str]:
    raw = _strip_provenance_noise_text(text)
    if not raw:
        return []
    normalized = _QUOTE_ELLIPSIS_RE.sub(" … ", raw)
    out: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"\s+…\s+", normalized):
        clean = normalize_inline_markdown(part).strip(" \"'`*[](){}")
        if len(clean) < 14:
            continue
        key = normalize_match_text(clean)
        if (not key) or (key in seen):
            continue
        seen.add(key)
        out.append(clean[:360])
        if len(out) >= 4:
            break
    return out


def _ordered_fragment_match_score(needle: str, haystack: str) -> tuple[float, int]:
    fragments = _quote_excerpt_fragments(needle)
    if len(fragments) < 2:
        return 0.0, 0
    haystack_norm = normalize_match_text(haystack)
    if not haystack_norm:
        return 0.0, 0
    matched = 0
    cursor = 0
    for fragment in fragments:
        fragment_norm = normalize_match_text(fragment)
        if not fragment_norm:
            continue
        idx = haystack_norm.find(fragment_norm, cursor)
        if idx < 0:
            break
        matched += 1
        cursor = idx + len(fragment_norm)
    if matched <= 0:
        return 0.0, 0
    score = 0.26 * float(matched)
    if matched >= 2:
        score += 0.84
    if matched >= len(fragments):
        score += 0.24
    return float(score), int(matched)

@memoize_render_computation(key=quote_binding_inputs)
def _quote_binding_score(needle: str, block: dict | None) -> tuple[float, str, int]:
    if not isinstance(block, dict):
        return -1.0, "", 0
    block_text_raw = str(block.get("raw_text") or block.get("text") or "").strip()
    block_text = normalize_inline_markdown(block_text_raw)
    probe = normalize_inline_markdown(needle)
    if not block_text or not probe:
        return -1.0, "", 0
    block_norm = normalize_match_text(block_text)
    probe_norm = normalize_match_text(probe)

    score = 0.0
    if probe_norm and probe_norm in block_norm:
        score += 1.54

    ordered_score, matched_fragments = _ordered_fragment_match_score(probe, block_text)
    score += ordered_score

    support_quote, quote_score = _best_evidence_quote_match(probe, block)
    score += 0.92 * float(quote_score)
    score += 0.52 * _text_token_overlap_score(probe, block_text)
    try:
        score += 0.34 * provenance_similarity(probe_norm[:520], block_norm[:520])
    except Exception:
        pass

    heading_path = str(block.get("heading_path") or "").strip()
    score += 0.08 * _text_token_overlap_score(probe, heading_path)
    if str(block.get("kind") or "").strip().lower() in {"paragraph", "blockquote"}:
        score += 0.05

    return float(score), str(support_quote or "").strip(), int(matched_fragments)


def _select_quote_claim_binding(
    segment: dict | None,
    block_lookup: dict[str, dict] | None = None,
) -> tuple[dict | None, str]:
    if not isinstance(segment, dict):
        return None, ""
    lookup = block_lookup or {}
    blocks = [
        block
        for block in lookup.values()
        if isinstance(block, dict)
        and str(block.get("kind") or "").strip().lower() in {"paragraph", "list_item", "blockquote"}
    ]
    if not blocks:
        return None, ""

    raw_markdown = str(segment.get("raw_markdown") or segment.get("text") or "").strip()
    quoted_spans = _extract_quoted_spans(raw_markdown, min_len=12)
    seeds = _dedupe_str_items(
        quoted_spans
        + [
            str(segment.get("anchor_text") or "").strip(),
            str(segment.get("evidence_quote") or "").strip(),
        ]
    )
    if not seeds and str(segment.get("kind") or "").strip().lower() == "blockquote":
        seeds = [normalize_inline_markdown(raw_markdown or str(segment.get("text") or ""))[:600]]
    if not seeds:
        return None, ""

    current_primary_id = str(segment.get("primary_block_id") or "").strip()
    current_primary = lookup.get(current_primary_id) if current_primary_id else None
    current_best = max((_quote_binding_score(seed, current_primary)[0] for seed in seeds), default=-1.0)

    best_block: dict | None = None
    best_quote = ""
    best_score = -1.0
    best_fragment_hits = 0
    for block in blocks:
        block_best_score = -1.0
        block_best_quote = ""
        block_best_hits = 0
        for seed in seeds:
            score, support_quote, matched_fragments = _quote_binding_score(seed, block)
            if score > block_best_score:
                block_best_score = score
                block_best_quote = support_quote
                block_best_hits = matched_fragments
        if block_best_score > best_score:
            best_block = block
            best_quote = block_best_quote
            best_score = block_best_score
            best_fragment_hits = block_best_hits

    if not isinstance(best_block, dict):
        return None, ""
    if best_score < 0.96:
        return None, ""
    if current_primary_id and str(best_block.get("block_id") or "").strip() == current_primary_id:
        return best_block, best_quote
    if current_best > 0 and best_score < (current_best + 0.12):
        return None, ""

    if best_fragment_hits >= 2:
        block_text = str(best_block.get("raw_text") or best_block.get("text") or "").strip()
        if block_text:
            best_quote = normalize_inline_markdown(block_text)[:900]
    elif not best_quote:
        best_quote = _best_evidence_quote(seeds[0], best_block)

    return best_block, str(best_quote or "").strip()


def _strict_identity_missing_reasons(segment: dict | None) -> list[str]:
    if not isinstance(segment, dict):
        return ["invalid_segment"]
    reasons: list[str] = []
    primary_block_id = str(segment.get("primary_block_id") or "").strip()
    evidence_block_ids = [
        str(item or "").strip()
        for item in list(segment.get("evidence_block_ids") or [])
        if str(item or "").strip()
    ]
    anchor_kind = str(segment.get("anchor_kind") or "").strip().lower()
    anchor_text = str(segment.get("anchor_text") or "").strip()
    evidence_quote = str(segment.get("evidence_quote") or "").strip()
    if not primary_block_id:
        reasons.append("missing_primary_block_id")
    if not evidence_block_ids:
        reasons.append("missing_evidence_block_ids")
    if not anchor_kind:
        reasons.append("missing_anchor_kind")
    if not (anchor_text or evidence_quote):
        reasons.append("missing_anchor_text_or_evidence_quote")
    return reasons


def _normalize_segment_hit_level(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"exact", "block", "heading", "none"}:
        return raw
    return ""


def _infer_segment_hit_level(segment: dict | None) -> str:
    if not isinstance(segment, dict):
        return "none"
    evidence_mode = str(segment.get("evidence_mode") or "").strip().lower()
    if evidence_mode != "direct":
        return "none"
    primary_block_id = str(segment.get("primary_block_id") or "").strip()
    primary_anchor_id = str(segment.get("primary_anchor_id") or "").strip()
    primary_heading_path = str(segment.get("primary_heading_path") or "").strip()
    anchor_kind = str(segment.get("anchor_kind") or "").strip().lower()
    if primary_block_id and primary_anchor_id and anchor_kind:
        return "exact"
    if primary_block_id:
        return "block"
    if primary_heading_path:
        return "heading"
    return "none"


def _annotate_provenance_hit_levels(segments: list[dict] | None) -> list[dict]:
    out: list[dict] = []
    for seg0 in list(segments or []):
        if not isinstance(seg0, dict):
            continue
        seg = dict(seg0)
        hit_level = _normalize_segment_hit_level(seg.get("hit_level"))
        if not hit_level:
            hit_level = _infer_segment_hit_level(seg)
        seg["hit_level"] = hit_level or "none"
        out.append(seg)
    return out


def _pick_blocks_with_llm(
    *,
    ds: DeepSeekChat | None,
    segment_text: str,
    segment_kind: str,
    is_formula_segment: bool,
    candidate_rows: list[dict],
    max_pick: int = 2,
) -> list[str]:
    if ds is None:
        return []
    rows = [row for row in list(candidate_rows or []) if isinstance(row, dict)]
    if len(rows) < 2:
        return []

    cand_rows = rows[: min(6, len(rows))]
    allowed_ids: set[str] = set()
    cand_lines: list[str] = []
    for idx, row in enumerate(cand_rows, start=1):
        block = row.get("block")
        if not isinstance(block, dict):
            continue
        block_id = str(block.get("block_id") or "").strip()
        if not block_id:
            continue
        allowed_ids.add(block_id)
        score = float(row.get("score") or 0.0)
        kind = str(block.get("kind") or "").strip()
        heading = str(block.get("heading_path") or "").strip()
        number = int(block.get("number") or 0)
        block_text_raw = str(block.get("raw_text") or block.get("text") or "")
        text = normalize_inline_markdown(block_text_raw)[:420]
        cand_lines.append(
            f"{idx}. block_id={block_id} kind={kind} number={number} score={score:.3f}\n"
            f"   heading={heading}\n"
            f"   text={text}"
        )
    if len(cand_lines) < 2:
        return []

    sys_msg = (
        "You are a strict evidence mapper. Choose source blocks that directly support the answer segment. "
        "If no candidate clearly supports, return empty ids."
    )
    formula_rule = (
        "- For formula segments, prioritize same equation number; if absent, allow mathematically equivalent form with different symbols.\n"
        if is_formula_segment else
        "- For non-formula segments, choose directly supporting original statements, not broad topic neighbors.\n"
    )
    user_msg = (
        "Task: choose at most "
        f"{max(1, int(max_pick))} block_id values.\n"
        "Rules:\n"
        "- Prefer exact semantic grounding over loose topic similarity.\n"
        + formula_rule
        + "- Do NOT guess.\n"
        + "Return JSON only: {\"ids\": [\"block_id\", ...]}.\n\n"
        + f"segment_kind={segment_kind}\n"
        + f"is_formula_segment={int(bool(is_formula_segment))}\n"
        + f"segment_text={segment_text[:520]}\n\n"
        + "candidates:\n"
        + "\n".join(cand_lines)
    )
    try:
        out = ds.chat(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=220,
        )
    except Exception:
        return []

    obj_text = _extract_json_object_text(out)
    if not obj_text:
        return []
    try:
        obj = json.loads(obj_text)
    except Exception:
        return []
    ids_raw = obj.get("ids") if isinstance(obj, dict) else []
    if not isinstance(ids_raw, list):
        return []
    picked: list[str] = []
    seen: set[str] = set()
    for it in ids_raw:
        bid = str(it or "").strip()
        if (not bid) or (bid in seen) or (bid not in allowed_ids):
            continue
        seen.add(bid)
        picked.append(bid)
        if len(picked) >= max(1, int(max_pick)):
            break
    return picked


def _ensure_provenance_block_entry(block_map: dict[str, dict], block: dict) -> None:
    block_id = str(block.get("block_id") or "").strip()
    if (not block_id) or (block_id in block_map):
        return
    block_map[block_id] = {
        "block_id": block_id,
        "anchor_id": str(block.get("anchor_id") or "").strip(),
        "kind": str(block.get("kind") or "").strip(),
        "heading_path": str(block.get("heading_path") or "").strip(),
        "text": str(block.get("text") or ""),
        "line_start": int(block.get("line_start") or 0),
        "line_end": int(block.get("line_end") or 0),
        "number": int(block.get("number") or 0),
    }


def _collect_paper_guide_block_pool(
    *,
    blocks: list[dict],
    answer_hits: list[dict],
    bound_source_path: str,
    bound_source_name: str,
) -> list[dict]:
    best_by_block: dict[str, dict] = {}

    def _block_formula_seed_score(block: dict) -> float:
        kind = str(block.get("kind") or "").strip().lower()
        text = str(block.get("text") or "")
        score = 0.0
        if kind == "equation":
            score += 0.34
        if "$$" in text or "\\begin{equation" in text.lower():
            score += 0.38
        if has_equation_signal(text):
            score += 0.22
        try:
            if int(block.get("number") or 0) > 0:
                score += 0.18
        except Exception:
            pass
        return score

    for hit in answer_hits or []:
        if not isinstance(hit, dict):
            continue
        if not _is_hit_from_bound_source(
            hit,
            bound_source_path=bound_source_path,
            bound_source_name=bound_source_name,
        ):
            continue
        meta = hit.get("meta", {}) or {}
        if not isinstance(meta, dict):
            meta = {}
        heading_hints: list[str] = []
        for value in (
            meta.get("ref_best_heading_path"),
            meta.get("heading_path"),
            meta.get("top_heading"),
        ):
            text = normalize_inline_markdown(str(value or ""))
            if text and text not in heading_hints:
                heading_hints.append(text)
        raw_locs = meta.get("ref_locs")
        if isinstance(raw_locs, list):
            for loc in raw_locs[:4]:
                if not isinstance(loc, dict):
                    continue
                hp = normalize_inline_markdown(str(loc.get("heading_path") or loc.get("heading") or ""))
                if hp and hp not in heading_hints:
                    heading_hints.append(hp)
        snippet_hints: list[str] = []
        raw_snips = meta.get("ref_show_snippets")
        if isinstance(raw_snips, list):
            for item in raw_snips[:4]:
                for text in _expand_match_snippet_hints(str(item or ""), max_items=4):
                    if text and text not in snippet_hints:
                        snippet_hints.append(text)
        hit_text = normalize_inline_markdown(str(hit.get("text") or ""))
        for text in _expand_match_snippet_hints(str(hit_text or ""), max_items=6):
            if text and text not in snippet_hints:
                snippet_hints.append(text)
        prefer_kind = str(meta.get("anchor_target_kind") or "").strip().lower()
        try:
            target_number = int(meta.get("anchor_target_number") or 0)
        except Exception:
            target_number = 0

        match_jobs: list[tuple[str, str]] = []
        if snippet_hints:
            for snippet in snippet_hints[:4]:
                for heading in heading_hints[:2] or [""]:
                    match_jobs.append((snippet, heading))
        elif heading_hints:
            for heading in heading_hints[:2]:
                match_jobs.append(("", heading))
        elif target_number > 0:
            match_jobs.append(("", ""))

        for snippet, heading in match_jobs[:8]:
            rows = match_source_blocks(
                blocks,
                snippet=snippet,
                heading_path=heading,
                prefer_kind=prefer_kind,
                target_number=target_number,
                limit=3,
            )
            for row in rows:
                block = row.get("block")
                if not isinstance(block, dict):
                    continue
                block_id = str(block.get("block_id") or "").strip()
                if not block_id:
                    continue
                score = float(row.get("score") or 0.0)
                prev = best_by_block.get(block_id)
                if prev is None or score > float(prev.get("score") or 0.0):
                    best_by_block[block_id] = {
                        "score": score,
                        "block": block,
                    }
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        block_id = str(block.get("block_id") or "").strip()
        if not block_id:
            continue
        seed_score = _block_formula_seed_score(block)
        if seed_score <= 0.0:
            continue
        prev = best_by_block.get(block_id)
        if prev is None or seed_score > float(prev.get("score") or 0.0):
            best_by_block[block_id] = {
                "score": seed_score,
                "block": block,
            }

    ranked = sorted(best_by_block.values(), key=lambda item: float(item.get("score") or 0.0), reverse=True)
    return ranked[:24]


def _apply_provenance_strict_identity_contract(
    segments: list[dict] | None,
) -> tuple[list[dict], dict[str, object]]:
    hardened: list[dict] = []
    must_locate_candidate_count = 0
    strict_identity_count = 0
    identity_missing_reasons: dict[str, int] = {}
    identity_missing_segments: list[dict[str, object]] = []

    for seg0 in list(segments or []):
        if not isinstance(seg0, dict):
            continue
        seg = dict(seg0)
        missing_reasons: list[str] = []
        if bool(seg.get("must_locate")):
            must_locate_candidate_count += 1
            missing_reasons = _strict_identity_missing_reasons(seg)
            if missing_reasons:
                seg["must_locate"] = False
                for reason in missing_reasons:
                    identity_missing_reasons[reason] = int(identity_missing_reasons.get(reason) or 0) + 1
                identity_missing_segments.append(
                    {
                        "segment_id": str(seg.get("segment_id") or "").strip(),
                        "claim_type": str(seg.get("claim_type") or "").strip(),
                        "reasons": missing_reasons,
                    }
                )
            else:
                strict_identity_count += 1
        seg["strict_identity_missing_reasons"] = missing_reasons
        hardened.append(seg)

    must_locate_count = sum(1 for seg in hardened if bool(seg.get("must_locate")))
    strict_identity_ready = bool(must_locate_candidate_count == strict_identity_count)
    if must_locate_candidate_count <= 0:
        strict_identity_ready = True
    return hardened, {
        "provenance_schema_version": int(_PAPER_GUIDE_PROVENANCE_SCHEMA_VERSION),
        "must_locate_candidate_count": int(must_locate_candidate_count),
        "must_locate_count": int(must_locate_count),
        "strict_identity_count": int(strict_identity_count),
        "strict_identity_ready": bool(strict_identity_ready),
        "identity_missing_reasons": identity_missing_reasons,
        "identity_missing_segments": identity_missing_segments,
    }


def _apply_provenance_required_coverage_contract(
    segments: list[dict] | None,
    *,
    block_lookup: dict[str, dict] | None = None,
    equation_index_rows: list[dict] | None = None,
    figure_index_rows: list[dict] | None = None,
) -> list[dict]:
    out: list[dict] = []
    lookup = block_lookup or {}
    block_order = {
        str(block_id): int((block or {}).get("order_index") or 0)
        for block_id, block in lookup.items()
        if str(block_id or "").strip()
    }
    formula_bundles: list[dict[str, object]] = []
    non_source_scope_active = False

    for seg0 in list(segments or []):
        if not isinstance(seg0, dict):
            continue
        seg = dict(seg0)
        claim_type = str(seg.get("claim_type") or "").strip().lower()
        evidence_mode = str(seg.get("evidence_mode") or "").strip().lower()
        segment_id = str(seg.get("segment_id") or "").strip()
        primary_block_id = str(seg.get("primary_block_id") or "").strip()
        raw_markdown = str(seg.get("raw_markdown") or seg.get("text") or "").strip()
        explicit_non_source = _is_explicit_non_source_segment(raw_markdown)
        seg["related_block_ids"] = _dedupe_str_items(seg.get("related_block_ids") or [])
        if claim_type in {"quote_claim", "blockquote_claim"} and evidence_mode == "direct":
            quote_block, quote_support = _select_quote_claim_binding(seg, lookup)
            if isinstance(quote_block, dict):
                quote_anchor = _longest_quoted_span(raw_markdown or str(seg.get("text") or ""), min_len=12)
                primary_block_id = str(quote_block.get("block_id") or "").strip()
                primary_anchor_id = str(quote_block.get("anchor_id") or "").strip()
                primary_heading_path = str(quote_block.get("heading_path") or "").strip()
                old_primary_block_id = str(seg.get("primary_block_id") or "").strip()
                evidence_block_ids = _dedupe_str_items([primary_block_id] + list(seg.get("evidence_block_ids") or []))
                support_block_ids = _dedupe_str_items(
                    ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != primary_block_id else [])
                    + list(seg.get("support_block_ids") or [])
                )
                seg["primary_block_id"] = primary_block_id
                seg["primary_anchor_id"] = primary_anchor_id
                seg["primary_heading_path"] = primary_heading_path
                seg["evidence_block_ids"] = evidence_block_ids
                seg["support_block_ids"] = support_block_ids
                if quote_support:
                    seg["evidence_quote"] = quote_support[:900]
                seg["anchor_text"] = str(quote_anchor or quote_support or seg.get("text") or "").strip()[:600]
        primary_block = lookup.get(primary_block_id) if primary_block_id else None
        if claim_type == "inline_formula_claim" and evidence_mode == "direct":
            inline_block, inline_anchor_text, inline_score = _select_inline_formula_claim_binding(seg, lookup)
            if isinstance(inline_block, dict):
                inline_block_id = str(inline_block.get("block_id") or "").strip()
                inline_anchor_id = str(inline_block.get("anchor_id") or "").strip()
                inline_heading_path = str(inline_block.get("heading_path") or "").strip()
                old_primary_block_id = str(seg.get("primary_block_id") or "").strip()
                evidence_block_ids = _dedupe_str_items(
                    [inline_block_id]
                    + ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                    + list(seg.get("evidence_block_ids") or [])
                )
                support_block_ids = _dedupe_str_items(
                    ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                    + list(seg.get("support_block_ids") or [])
                )
                seg["must_locate"] = True
                seg["anchor_kind"] = "inline_formula"
                seg["anchor_text"] = str(inline_anchor_text or seg.get("anchor_text") or "").strip()[:900]
                seg["evidence_quote"] = _best_evidence_quote(str(seg.get("text") or ""), inline_block)[:900]
                seg["primary_block_id"] = inline_block_id
                seg["primary_anchor_id"] = inline_anchor_id
                seg["primary_heading_path"] = inline_heading_path
                seg["evidence_block_ids"] = evidence_block_ids
                seg["support_block_ids"] = support_block_ids
                seg["related_block_ids"] = _dedupe_str_items(
                    ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                    + list(seg.get("related_block_ids") or [])
                )
                seg["formula_origin"] = "explanation"
                seg["mapping_quality"] = max(float(seg.get("mapping_quality") or 0.0), float(inline_score))
                primary_block_id = inline_block_id
                primary_block = inline_block
            else:
                seg["must_locate"] = False
                seg["locate_policy"] = "hidden"
                seg["locate_surface_policy"] = "hidden"
                seg["formula_origin"] = "derived"
                seg["claim_group_id"] = ""
                seg["claim_group_kind"] = ""
                out.append(seg)
                if explicit_non_source and _opens_non_source_scope(raw_markdown):
                    non_source_scope_active = True
                continue
        if claim_type == "formula_claim" and evidence_mode == "direct":
            inline_formula_surface = _pick_primary_inline_formula_span(raw_markdown or str(seg.get("text") or ""))
            display_formula_surface = _extract_display_formula_snippet(raw_markdown or str(seg.get("text") or ""))
            if inline_formula_surface and (not display_formula_surface):
                inline_block, inline_anchor_text, inline_score = _select_inline_formula_claim_binding(seg, lookup)
                if isinstance(inline_block, dict):
                    inline_block_id = str(inline_block.get("block_id") or "").strip()
                    inline_anchor_id = str(inline_block.get("anchor_id") or "").strip()
                    inline_heading_path = str(inline_block.get("heading_path") or "").strip()
                    old_primary_block_id = str(seg.get("primary_block_id") or "").strip()
                    evidence_block_ids = _dedupe_str_items(
                        [inline_block_id]
                        + ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                        + list(seg.get("evidence_block_ids") or [])
                    )
                    support_block_ids = _dedupe_str_items(
                        ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                        + list(seg.get("support_block_ids") or [])
                    )
                    seg["claim_type"] = "inline_formula_claim"
                    seg["must_locate"] = True
                    seg["anchor_kind"] = "inline_formula"
                    seg["anchor_text"] = str(inline_anchor_text or inline_formula_surface).strip()[:900]
                    seg["evidence_quote"] = _best_evidence_quote(str(seg.get("text") or ""), inline_block)[:900]
                    seg["primary_block_id"] = inline_block_id
                    seg["primary_anchor_id"] = inline_anchor_id
                    seg["primary_heading_path"] = inline_heading_path
                    seg["evidence_block_ids"] = evidence_block_ids
                    seg["support_block_ids"] = support_block_ids
                    seg["related_block_ids"] = _dedupe_str_items(
                        ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                        + list(seg.get("related_block_ids") or [])
                    )
                    seg["formula_origin"] = "explanation"
                    seg["mapping_quality"] = max(float(seg.get("mapping_quality") or 0.0), float(inline_score))
                    primary_block_id = inline_block_id
                    primary_block = inline_block
                    claim_type = "inline_formula_claim"
                else:
                    seg["must_locate"] = False
                    seg["locate_policy"] = "hidden"
                    seg["locate_surface_policy"] = "hidden"
                    seg["formula_origin"] = "derived"
                    seg["claim_group_id"] = ""
                    seg["claim_group_kind"] = ""
                    out.append(seg)
                    if explicit_non_source and _opens_non_source_scope(raw_markdown):
                        non_source_scope_active = True
                    continue
            primary_formula_alignment = _formula_claim_alignment_score(seg, primary_block)
            should_try_equation_index = bool(display_formula_surface) and (
                (not isinstance(primary_block, dict))
                or (not _is_provenance_formula_block(primary_block))
                or (primary_formula_alignment < 0.78)
            )
            if should_try_equation_index:
                equation_block, equation_score = _select_equation_index_binding(
                    seg,
                    block_lookup=lookup,
                    equation_index_rows=equation_index_rows,
                )
                if isinstance(equation_block, dict):
                    equation_block_id = str(equation_block.get("block_id") or "").strip()
                    equation_anchor_id = str(equation_block.get("anchor_id") or "").strip()
                    equation_heading_path = str(equation_block.get("heading_path") or "").strip()
                    old_primary_block_id = str(seg.get("primary_block_id") or "").strip()
                    evidence_block_ids = _dedupe_str_items(
                        [equation_block_id]
                        + ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != equation_block_id else [])
                        + list(seg.get("evidence_block_ids") or [])
                    )
                    support_block_ids = _dedupe_str_items(
                        ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != equation_block_id else [])
                        + list(seg.get("support_block_ids") or [])
                    )
                    seg["must_locate"] = True
                    seg["anchor_kind"] = "equation"
                    seg["anchor_text"] = _formula_anchor_text(
                        raw_markdown,
                        str(seg.get("text") or "").strip(),
                        equation_block,
                    )[:900]
                    seg["evidence_quote"] = str(
                        _extract_display_formula_snippet(
                            str(equation_block.get("raw_text") or equation_block.get("text") or "")
                        )
                        or _best_evidence_quote(str(seg.get("text") or ""), equation_block)
                        or seg.get("evidence_quote")
                        or ""
                    ).strip()[:900]
                    seg["primary_block_id"] = equation_block_id
                    seg["primary_anchor_id"] = equation_anchor_id
                    seg["primary_heading_path"] = equation_heading_path
                    seg["evidence_block_ids"] = evidence_block_ids
                    seg["support_block_ids"] = support_block_ids
                    seg["related_block_ids"] = _dedupe_str_items(
                        ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != equation_block_id else [])
                        + list(seg.get("related_block_ids") or [])
                    )
                    seg["formula_origin"] = "source"
                    seg["mapping_quality"] = max(float(seg.get("mapping_quality") or 0.0), float(equation_score))
                    primary_block_id = equation_block_id
                    primary_block = equation_block
            if not _is_formula_claim_source_grounded(seg, primary_block):
                inline_block, inline_anchor_text, inline_score = _select_inline_formula_claim_binding(seg, lookup)
                if isinstance(inline_block, dict):
                    inline_block_id = str(inline_block.get("block_id") or "").strip()
                    inline_anchor_id = str(inline_block.get("anchor_id") or "").strip()
                    inline_heading_path = str(inline_block.get("heading_path") or "").strip()
                    old_primary_block_id = str(seg.get("primary_block_id") or "").strip()
                    evidence_block_ids = _dedupe_str_items(
                        [inline_block_id]
                        + ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                        + list(seg.get("evidence_block_ids") or [])
                    )
                    support_block_ids = _dedupe_str_items(
                        ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                        + list(seg.get("support_block_ids") or [])
                    )
                    seg["claim_type"] = "inline_formula_claim"
                    seg["must_locate"] = True
                    seg["anchor_kind"] = "inline_formula"
                    seg["anchor_text"] = str(inline_anchor_text or "").strip()[:900]
                    seg["evidence_quote"] = _best_evidence_quote(str(seg.get("text") or ""), inline_block)[:900]
                    seg["primary_block_id"] = inline_block_id
                    seg["primary_anchor_id"] = inline_anchor_id
                    seg["primary_heading_path"] = inline_heading_path
                    seg["evidence_block_ids"] = evidence_block_ids
                    seg["support_block_ids"] = support_block_ids
                    seg["related_block_ids"] = _dedupe_str_items(
                        ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != inline_block_id else [])
                        + list(seg.get("related_block_ids") or [])
                    )
                    seg["formula_origin"] = "explanation"
                    seg["mapping_quality"] = max(float(seg.get("mapping_quality") or 0.0), float(inline_score))
                    primary_block_id = inline_block_id
                    primary_block = inline_block
                    claim_type = "inline_formula_claim"
                else:
                    seg["must_locate"] = False
                    seg["locate_policy"] = "hidden"
                    seg["locate_surface_policy"] = "hidden"
                    seg["formula_origin"] = "derived"
                    seg["claim_group_id"] = ""
                    seg["claim_group_kind"] = ""
                    out.append(seg)
                    if explicit_non_source and _opens_non_source_scope(raw_markdown):
                        non_source_scope_active = True
                    continue
        # Figure/panel claims can be synthesized (no direct quote), but we can still bind them
        # to the structured figure index so locate works (caption-first).
        if claim_type in {"figure_claim", "figure_panel"} and evidence_mode in {"direct", "synthesis"}:
            figure_block, caption_block = _select_figure_claim_binding(
                seg,
                lookup,
                figure_index_rows=figure_index_rows,
            )
            if figure_block or caption_block:
                # Promote synthesized figure/panel claims to direct once we have a concrete binding.
                if str(seg.get("evidence_mode") or "").strip().lower() == "synthesis":
                    seg["evidence_mode"] = "direct"
                # Prefer caption blocks as the primary locate target when available so
                # first-click locate lands on the descriptive text instead of the
                # figure placeholder block ("Figure N").
                primary_block = caption_block or figure_block or {}
                primary_block_id = str(primary_block.get("block_id") or "").strip()
                primary_anchor_id = str(primary_block.get("anchor_id") or "").strip()
                primary_heading_path = str(primary_block.get("heading_path") or "").strip()
                old_primary_block_id = str(seg.get("primary_block_id") or "").strip()
                evidence_block_ids = _dedupe_str_items(
                    [primary_block_id]
                    + ([str(figure_block.get("block_id") or "").strip()] if isinstance(figure_block, dict) else [])
                    + list(seg.get("evidence_block_ids") or [])
                )
                support_block_ids = _dedupe_str_items(
                    ([old_primary_block_id] if old_primary_block_id and old_primary_block_id != primary_block_id else [])
                    + list(seg.get("support_block_ids") or [])
                )
                seg["primary_block_id"] = primary_block_id
                seg["primary_anchor_id"] = primary_anchor_id
                seg["primary_heading_path"] = primary_heading_path
                # Ensure hit_level can reach "exact" for strict-locate figure claims.
                # _annotate_provenance_hit_levels() considers (block_id, anchor_id, anchor_kind).
                if not str(seg.get("anchor_kind") or "").strip():
                    seg["anchor_kind"] = _default_anchor_kind_for_block(primary_block)
                seg["evidence_block_ids"] = evidence_block_ids
                seg["support_block_ids"] = support_block_ids
                figure_meta = figure_block or caption_block or primary_block or {}
                try:
                    figure_number = int(
                        figure_meta.get("paper_figure_number")
                        or figure_meta.get("number")
                        or seg.get("paper_figure_number")
                        or seg.get("anchor_target_number")
                        or 0
                    )
                except Exception:
                    figure_number = 0
                figure_id = str(figure_meta.get("figure_id") or "").strip()
                figure_scope = normalize_figure_scope(figure_meta.get("figure_scope")) or normalize_figure_scope(
                    seg.get("figure_scope") or seg.get("support_slot_figure_scope") or seg.get("anchor_target_scope")
                )
                figure_key = str(figure_meta.get("figure_key") or "").strip() or (
                    f"{figure_scope}:{figure_number}" if figure_scope and figure_number > 0 else ""
                )
                if figure_id:
                    seg["figure_id"] = figure_id
                if figure_number > 0:
                    seg["paper_figure_number"] = figure_number
                    seg["anchor_target_number"] = figure_number
                if figure_scope:
                    seg["figure_scope"] = figure_scope
                    seg["anchor_target_scope"] = figure_scope
                if figure_key:
                    seg["figure_key"] = figure_key
                    seg["anchor_target_key"] = figure_key
                seg["caption_block_id"] = str((caption_block or {}).get("block_id") or "").strip()
                seg["asset_name"] = str(figure_meta.get("asset_name") or "").strip()
                seg["asset_name_alias"] = str(figure_meta.get("asset_name_alias") or "").strip()
                seg["jump_surface"] = "figure_caption" if isinstance(caption_block, dict) else "figure_asset"
                if isinstance(caption_block, dict):
                    caption_text = str(caption_block.get("raw_text") or caption_block.get("text") or "").strip()
                    if caption_text:
                        seg["anchor_text"] = caption_text[:480]
                        seg["evidence_quote"] = caption_text[:900]
                # With a concrete figure/caption target, this segment should be locate-capable.
                seg["must_locate"] = True
        if non_source_scope_active and _is_non_source_scope_boundary(raw_markdown):
            non_source_scope_active = False
        non_source_scoped = bool(explicit_non_source or non_source_scope_active)
        locate_policy = "hidden"
        locate_surface_policy = "hidden"
        claim_group_id = ""
        claim_group_kind = ""
        formula_origin = str(seg.get("formula_origin") or "").strip().lower()

        if non_source_scoped:
            locate_policy = "hidden"
            locate_surface_policy = "hidden"
            seg["must_locate"] = False
        elif claim_type in {"quote_claim", "blockquote_claim"} and evidence_mode == "direct":
            locate_policy = "required"
            locate_surface_policy = "primary"
            claim_group_kind = "quote_bundle"
            claim_group_id = f"quote_bundle:{primary_block_id or segment_id or uuid.uuid4().hex[:8]}"
        elif claim_type == "formula_claim" and evidence_mode == "direct":
            locate_policy = "required"
            locate_surface_policy = "primary"
            formula_origin = "source"
        elif claim_type == "inline_formula_claim" and evidence_mode == "direct":
            locate_policy = "required"
            locate_surface_policy = "secondary"
            formula_origin = "explanation"
        elif claim_type == "figure_claim" and evidence_mode == "direct":
            locate_policy = "required"
            locate_surface_policy = "primary"
        elif claim_type == "shell_sentence":
            locate_policy = "hidden"
        elif bool(seg.get("must_locate")):
            locate_policy = "required"
            locate_surface_policy = "primary"
        elif evidence_mode == "direct":
            locate_policy = "optional"
            locate_surface_policy = "hidden"

        if claim_type == "formula_claim" and evidence_mode == "direct" and not non_source_scoped:
            bundle_key = primary_block_id or segment_id or uuid.uuid4().hex[:8]
            claim_group_id = f"formula_bundle:{bundle_key}"
            claim_group_kind = "formula_bundle"
            formula_bundles.append(
                {
                    "segment_id": segment_id,
                    "segment_index": int(seg.get("segment_index") or 0),
                    "primary_block_id": primary_block_id,
                    "primary_anchor_id": str(seg.get("primary_anchor_id") or "").strip(),
                    "primary_heading_path": str(seg.get("primary_heading_path") or "").strip(),
                    "equation_number": int(seg.get("equation_number") or 0),
                    "anchor_text": str(seg.get("anchor_text") or "").strip(),
                    "evidence_quote": str(seg.get("evidence_quote") or "").strip(),
                    "claim_group_id": claim_group_id,
                    "claim_group_kind": claim_group_kind,
                    "source_block_order": int(block_order.get(primary_block_id) or 0),
                    "alignment_score": _formula_claim_alignment_score(seg, primary_block),
                }
            )
        elif claim_type == "inline_formula_claim" and evidence_mode == "direct" and not non_source_scoped:
            related_formula_block_id = next(
                (
                    str(item or "").strip()
                    for item in list(seg.get("related_block_ids") or [])
                    if str(item or "").strip()
                ),
                "",
            )
            bundle_key = related_formula_block_id or primary_block_id or segment_id or uuid.uuid4().hex[:8]
            claim_group_id = f"formula_bundle:{bundle_key}"
            claim_group_kind = "formula_bundle"

        seg["locate_policy"] = locate_policy
        seg["locate_surface_policy"] = locate_surface_policy
        seg["claim_group_id"] = claim_group_id
        seg["claim_group_kind"] = claim_group_kind
        seg["formula_origin"] = formula_origin
        out.append(seg)
        if explicit_non_source and _opens_non_source_scope(raw_markdown):
            non_source_scope_active = True

    if not out or not formula_bundles:
        inline_formula_groups: dict[str, list[dict]] = {}
        for seg in out:
            if not isinstance(seg, dict):
                continue
            if str(seg.get("claim_type") or "").strip().lower() != "inline_formula_claim":
                continue
            if str(seg.get("claim_group_kind") or "").strip().lower() != "formula_bundle":
                continue
            inline_formula_groups.setdefault(str(seg.get("claim_group_id") or "").strip(), []).append(seg)
        for items in inline_formula_groups.values():
            dedupe_by_key: dict[str, list[dict]] = {}
            for seg in items:
                key = " :: ".join(
                    [
                        str(seg.get("primary_block_id") or "").strip(),
                        _normalize_formula_compare_text(str(seg.get("anchor_text") or ""))[:420],
                    ]
                ).strip()
                if not key:
                    continue
                dedupe_by_key.setdefault(key, []).append(seg)
            for dup_items in dedupe_by_key.values():
                if len(dup_items) <= 1:
                    continue
                dup_items.sort(
                    key=lambda seg: (
                        -len(str(seg.get("anchor_text") or seg.get("evidence_quote") or "")),
                        int(seg.get("segment_index") or 0),
                    )
                )
                keep = dup_items[0]
                keep["locate_surface_policy"] = "secondary"
                for seg in dup_items[1:]:
                    seg["must_locate"] = False
                    seg["locate_policy"] = "hidden"
                    seg["locate_surface_policy"] = "hidden"
        quote_groups: dict[str, list[dict]] = {}
        for seg in out:
            if not isinstance(seg, dict):
                continue
            if str(seg.get("claim_group_kind") or "").strip().lower() != "quote_bundle":
                continue
            quote_groups.setdefault(str(seg.get("claim_group_id") or "").strip(), []).append(seg)
        for items in quote_groups.values():
            dedupe_by_key: dict[str, list[dict]] = {}
            for seg in items:
                key = " :: ".join(
                    [
                        str(seg.get("primary_block_id") or "").strip(),
                        normalize_match_text(
                            str(seg.get("anchor_text") or seg.get("evidence_quote") or seg.get("text") or "")
                        )[:420],
                    ]
                ).strip()
                if not key:
                    continue
                dedupe_by_key.setdefault(key, []).append(seg)
            for dup_items in dedupe_by_key.values():
                if len(dup_items) <= 1:
                    continue
                dup_items.sort(
                    key=lambda seg: (
                        -len(str(seg.get("anchor_text") or seg.get("evidence_quote") or "")),
                        int(seg.get("segment_index") or 0),
                    )
                )
                keep = dup_items[0]
                keep["locate_surface_policy"] = "primary"
                for seg in dup_items[1:]:
                    seg["must_locate"] = False
                    seg["locate_policy"] = "hidden"
                    seg["locate_surface_policy"] = "hidden"
        return _assign_claim_group_targets(out)

    bundle_items_by_id: dict[str, list[dict[str, object]]] = {}
    for bundle in formula_bundles:
        bundle_id = str(bundle.get("claim_group_id") or "").strip()
        if not bundle_id:
            continue
        bundle_items_by_id.setdefault(bundle_id, []).append(bundle)

    bundle_formula_segment_ids: set[str] = set()
    representative_bundles: list[dict[str, object]] = []
    for bundle_id, items in bundle_items_by_id.items():
        ranked_items = sorted(
            items,
            key=lambda item: (
                -float(item.get("alignment_score") or 0.0),
                -(1 if int(item.get("equation_number") or 0) > 0 else 0),
                -len(str(item.get("anchor_text") or item.get("evidence_quote") or "")),
                int(item.get("segment_index") or 0),
            ),
        )
        if not ranked_items:
            continue
        primary_item = ranked_items[0]
        representative_bundles.append(primary_item)
        primary_segment_id = str(primary_item.get("segment_id") or "").strip()
        for seg in out:
            if str(seg.get("claim_group_id") or "").strip() != bundle_id:
                continue
            if str(seg.get("claim_type") or "").strip().lower() != "formula_claim":
                continue
            segment_id = str(seg.get("segment_id") or "").strip()
            if not segment_id:
                continue
            bundle_formula_segment_ids.add(segment_id)
            if segment_id == primary_segment_id:
                seg["must_locate"] = True
                seg["locate_policy"] = "required"
                seg["locate_surface_policy"] = "primary"
                seg["formula_origin"] = "source"
                continue
            seg["must_locate"] = False
            seg["locate_policy"] = "hidden"
            seg["locate_surface_policy"] = "hidden"
            seg["formula_origin"] = "derived"

    used_segment_ids: set[str] = set(bundle_formula_segment_ids)
    for bundle in representative_bundles:
        formula_segment_id = str(bundle.get("segment_id") or "").strip()
        if formula_segment_id:
            used_segment_ids.add(formula_segment_id)
        formula_block_id = str(bundle.get("primary_block_id") or "").strip()
        formula_anchor_id = str(bundle.get("primary_anchor_id") or "").strip()
        formula_heading_path = str(bundle.get("primary_heading_path") or "").strip()
        formula_number = int(bundle.get("equation_number") or 0)
        formula_text = str(bundle.get("anchor_text") or bundle.get("evidence_quote") or "").strip()
        formula_order = int(bundle.get("source_block_order") or 0)
        claim_group_id = str(bundle.get("claim_group_id") or "").strip()
        claim_group_kind = str(bundle.get("claim_group_kind") or "").strip()
        formula_seg_index = int(bundle.get("segment_index") or 0)
        if not formula_block_id:
            continue

        for seg in out:
            segment_id = str(seg.get("segment_id") or "").strip()
            if (not segment_id) or (segment_id in used_segment_ids):
                continue
            evidence_mode = str(seg.get("evidence_mode") or "").strip().lower()
            if evidence_mode != "direct":
                continue
            claim_type = str(seg.get("claim_type") or "").strip().lower()
            if claim_type in {"formula_claim", "inline_formula_claim", "quote_claim", "blockquote_claim", "figure_claim"}:
                continue
            raw_markdown = str(seg.get("raw_markdown") or seg.get("text") or "").strip()
            segment_text = str(seg.get("text") or "").strip()
            if not segment_text:
                continue
            source_primary_block_id = str(seg.get("primary_block_id") or "").strip()
            source_order = int(block_order.get(source_primary_block_id) or 0)
            source_distance = 0
            if formula_order > 0 and source_order > 0:
                source_distance = abs(source_order - formula_order)
            else:
                source_distance = abs(int(seg.get("segment_index") or 0) - formula_seg_index)
            if source_distance <= 0 or source_distance > 2:
                continue
            score = _equation_explanation_score(
                segment_text=segment_text,
                raw_markdown=raw_markdown,
                formula_text=formula_text,
                equation_number=formula_number,
                source_distance=source_distance,
            )
            if score < 0.58:
                continue
            explanation_block = lookup.get(source_primary_block_id) if source_primary_block_id else None
            explanation_block_id = str((explanation_block or {}).get("block_id") or source_primary_block_id).strip()
            explanation_anchor_id = str((explanation_block or {}).get("anchor_id") or seg.get("primary_anchor_id") or "").strip()
            explanation_heading_path = str((explanation_block or {}).get("heading_path") or seg.get("primary_heading_path") or "").strip()
            explanation_anchor_kind = str(seg.get("anchor_kind") or "").strip().lower() or "sentence"
            if explanation_anchor_kind in {"equation", "figure", "quote"}:
                explanation_anchor_kind = "sentence"
            related_block_ids = _dedupe_str_items([formula_block_id] + list(seg.get("related_block_ids") or []))
            if (not explanation_block_id) or explanation_block_id == formula_block_id:
                seg["claim_type"] = "equation_explanation_claim"
                seg["must_locate"] = False
                seg["locate_policy"] = "hidden"
                seg["locate_surface_policy"] = "hidden"
                seg["formula_origin"] = "explanation"
                seg["claim_group_id"] = claim_group_id
                seg["claim_group_kind"] = claim_group_kind
                seg["related_block_ids"] = related_block_ids
                used_segment_ids.add(segment_id)
                continue
            evidence_block_ids = _dedupe_str_items(
                [explanation_block_id, formula_block_id]
                + list(seg.get("evidence_block_ids") or [])
            )
            support_block_ids = _dedupe_str_items(
                ([formula_block_id] if formula_block_id and formula_block_id != explanation_block_id else [])
                + ([source_primary_block_id] if source_primary_block_id and source_primary_block_id not in {formula_block_id, explanation_block_id} else [])
                + list(seg.get("support_block_ids") or [])
            )
            seg["claim_type"] = "equation_explanation_claim"
            seg["must_locate"] = True
            seg["anchor_kind"] = explanation_anchor_kind
            seg["equation_number"] = int(formula_number or 0)
            seg["primary_block_id"] = explanation_block_id
            seg["primary_anchor_id"] = explanation_anchor_id
            seg["primary_heading_path"] = explanation_heading_path or formula_heading_path
            seg["evidence_block_ids"] = evidence_block_ids
            seg["support_block_ids"] = support_block_ids
            seg["locate_policy"] = "required"
            seg["locate_surface_policy"] = "secondary"
            seg["claim_group_id"] = claim_group_id
            seg["claim_group_kind"] = claim_group_kind
            seg["formula_origin"] = "explanation"
            seg["related_block_ids"] = related_block_ids
            anchor_text = str(seg.get("anchor_text") or "").strip()
            if not anchor_text:
                seg["anchor_text"] = str(segment_text or raw_markdown)[:900]
            used_segment_ids.add(segment_id)

    quote_groups: dict[str, list[dict]] = {}
    for seg in out:
        if not isinstance(seg, dict):
            continue
        if str(seg.get("claim_group_kind") or "").strip().lower() != "quote_bundle":
            continue
        quote_groups.setdefault(str(seg.get("claim_group_id") or "").strip(), []).append(seg)
    for items in quote_groups.values():
        dedupe_by_key: dict[str, list[dict]] = {}
        for seg in items:
            key = " :: ".join(
                [
                    str(seg.get("primary_block_id") or "").strip(),
                    normalize_match_text(
                        str(seg.get("anchor_text") or seg.get("evidence_quote") or seg.get("text") or "")
                    )[:420],
                ]
            ).strip()
            if not key:
                continue
            dedupe_by_key.setdefault(key, []).append(seg)
        for dup_items in dedupe_by_key.values():
            if len(dup_items) <= 1:
                continue
            dup_items.sort(
                key=lambda seg: (
                    -len(str(seg.get("anchor_text") or seg.get("evidence_quote") or "")),
                    int(seg.get("segment_index") or 0),
                )
            )
            keep = dup_items[0]
            keep["locate_surface_policy"] = "primary"
            for seg in dup_items[1:]:
                seg["must_locate"] = False
                seg["locate_policy"] = "hidden"
                seg["locate_surface_policy"] = "hidden"

    inline_formula_groups: dict[str, list[dict]] = {}
    for seg in out:
        if not isinstance(seg, dict):
            continue
        if str(seg.get("claim_type") or "").strip().lower() != "inline_formula_claim":
            continue
        if str(seg.get("claim_group_kind") or "").strip().lower() != "formula_bundle":
            continue
        inline_formula_groups.setdefault(str(seg.get("claim_group_id") or "").strip(), []).append(seg)
    for items in inline_formula_groups.values():
        dedupe_by_key: dict[str, list[dict]] = {}
        for seg in items:
            key = " :: ".join(
                [
                    str(seg.get("primary_block_id") or "").strip(),
                    _normalize_formula_compare_text(str(seg.get("anchor_text") or ""))[:420],
                ]
            ).strip()
            if not key:
                continue
            dedupe_by_key.setdefault(key, []).append(seg)
        for dup_items in dedupe_by_key.values():
            if len(dup_items) <= 1:
                continue
            dup_items.sort(
                key=lambda seg: (
                    -len(str(seg.get("anchor_text") or seg.get("evidence_quote") or "")),
                    int(seg.get("segment_index") or 0),
                )
            )
            keep = dup_items[0]
            keep["locate_surface_policy"] = "secondary"
            for seg in dup_items[1:]:
                seg["must_locate"] = False
                seg["locate_policy"] = "hidden"
                seg["locate_surface_policy"] = "hidden"

    return _assign_claim_group_targets(out)


def _build_paper_guide_answer_provenance(
    *,
    answer: str,
    answer_hits: list[dict],
    bound_source_path: str,
    bound_source_name: str,
    db_dir: Path | str | None,
    settings_obj: object | None = None,
    llm_rerank: bool = False,
    support_resolution: list[dict] | None = None,
    primary_evidence: dict | None = None,
) -> dict | None:
    source_path = str(bound_source_path or "").strip()
    if not source_path:
        return None
    normalized_primary_evidence = _normalize_provenance_primary_evidence(
        primary_evidence,
        source_path=source_path,
        source_name=str(bound_source_name or Path(source_path).name or "").strip(),
    )
    md_path = _resolve_paper_guide_md_path(source_path, db_dir=db_dir)
    if md_path is None:
        return None
    try:
        blocks = load_source_blocks(md_path)
    except Exception:
        return None
    if not blocks:
        return None
    block_lookup = {
        str(block.get("block_id") or "").strip(): dict(block)
        for block in blocks
        if isinstance(block, dict) and str(block.get("block_id") or "").strip()
    }
    try:
        anchor_index_rows = load_paper_guide_anchor_index(md_path)
    except Exception:
        anchor_index_rows = []
    anchor_block_lookup, anchor_lookup_by_anchor_id = _build_anchor_provenance_lookup(anchor_index_rows)
    for block_id, block in anchor_block_lookup.items():
        if block_id and block_id not in block_lookup:
            block_lookup[block_id] = dict(block)
    try:
        equation_index_rows = load_paper_guide_equation_index(md_path)
    except Exception:
        equation_index_rows = []
    try:
        figure_index_rows = load_paper_guide_figure_index(md_path)
    except Exception:
        figure_index_rows = []

    def _is_heading_block(block: dict) -> bool:
        return str(block.get("kind") or "").strip().lower() == "heading"

    def _is_reference_section_block(block: dict) -> bool:
        # References headings and reference list entries are very high-entropy and tend to spuriously match
        # arbitrary snippets (especially for cross-language / paraphrased answers). Default to excluding them
        # from evidence mapping.
        hp = str(block.get("heading_path") or "").strip().lower()
        if "references" in hp:
            return True
        txt = str(block.get("text") or block.get("raw_text") or "").strip()
        if re.match(r"^\[\s*\d{1,4}\s*\]\s+", txt):
            return True
        return False

    blocks_for_match = [
        dict(block)
        for block in blocks
        if isinstance(block, dict) and (not _is_heading_block(block)) and (not _is_reference_section_block(block))
    ]

    evidence_pool = _collect_paper_guide_block_pool(
        blocks=blocks,
        answer_hits=answer_hits,
        bound_source_path=bound_source_path,
        bound_source_name=bound_source_name,
    )
    mapping_mode = "fast"
    pool_mode = "retrieval"
    empty_contract_meta = {
        "provenance_schema_version": int(_PAPER_GUIDE_PROVENANCE_SCHEMA_VERSION),
        "must_locate_candidate_count": 0,
        "must_locate_count": 0,
        "strict_identity_count": 0,
        "strict_identity_ready": True,
        "identity_missing_reasons": {},
        "identity_missing_segments": [],
    }

    def _env_truthy(name: str, default: str) -> bool:
        raw = str(os.environ.get(name, default) or "").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    try:
        # Merging a small retrieval pool with the full document can cause over-binding
        # (segments drifting away from the retrieved context). Keep this opt-in.
        min_pool = int(os.environ.get("KB_PROVENANCE_FULLDOC_MIN_POOL", "0") or 0)
    except Exception:
        min_pool = 0
    min_pool = max(0, min(120, min_pool))
    try:
        max_full_doc_blocks = int(os.environ.get("KB_PROVENANCE_FULLDOC_MAX_BLOCKS", "650") or 650)
    except Exception:
        max_full_doc_blocks = 650
    max_full_doc_blocks = max(40, min(2400, max_full_doc_blocks))

    full_doc_candidates_enabled = _env_truthy("KB_PROVENANCE_FULLDOC_CANDIDATES", "1")

    candidate_blocks = [
        dict(item.get("block") or {})
        for item in (evidence_pool or [])
        if isinstance(item.get("block"), dict)
        and (not _is_heading_block(item.get("block") or {}))
        and (not _is_reference_section_block(item.get("block") or {}))
    ]
    if full_doc_candidates_enabled and len(blocks) <= max_full_doc_blocks:
        if not candidate_blocks:
            # Retrieval occasionally misses entirely (especially for cross-language queries). Falling back to a
            # full-document candidate pool is slower but avoids "no evidence to locate" failures.
            candidate_blocks = list(blocks_for_match)
            pool_mode = "full_doc_fallback"
        elif len(candidate_blocks) < min_pool:
            seen: set[str] = set()
            merged: list[dict] = []
            for block in candidate_blocks:
                bid = str(block.get("block_id") or "").strip()
                if not bid or bid in seen:
                    continue
                seen.add(bid)
                merged.append(block)
            for block in blocks_for_match:
                if not isinstance(block, dict):
                    continue
                bid = str(block.get("block_id") or "").strip()
                if not bid or bid in seen:
                    continue
                seen.add(bid)
                merged.append(dict(block))
            candidate_blocks = merged
            pool_mode = "merged_full_doc"
    elif not candidate_blocks:
        # Keep the previous behavior for very large documents unless explicitly asked to include the full doc.
        out = {
            "version": int(_PAPER_GUIDE_PROVENANCE_SCHEMA_VERSION),
            "source_path": source_path,
            "source_name": str(bound_source_name or Path(source_path).name or "").strip(),
            "md_path": str(md_path),
            "doc_id": str(blocks[0].get("doc_id") or ""),
            "segments": [],
            "block_map": {},
            "status": "no_evidence_pool",
            "mapping_mode": mapping_mode,
            "pool_mode": pool_mode,
            "llm_rerank_enabled": bool(llm_rerank),
            "llm_rerank_calls": 0,
            **empty_contract_meta,
        }
        if normalized_primary_evidence:
            out["primary_evidence"] = dict(normalized_primary_evidence)
        return out
    block_map: dict[str, dict] = {}
    segments_out: list[dict] = []
    segments = split_answer_segments(answer)
    llm_picker: DeepSeekChat | None = None
    llm_calls_used = 0
    try:
        llm_max_calls = int(os.environ.get("KB_PROVENANCE_LLM_MAX_CALLS", "3") or 3)
    except Exception:
        llm_max_calls = 3
    llm_max_calls = max(0, min(6, llm_max_calls))
    if bool(llm_rerank) and (llm_max_calls > 0):
        try:
            llm_picker = DeepSeekChat(settings_obj) if settings_obj is not None else None
        except Exception:
            llm_picker = None

    def _probe_variants(text: str) -> list[str]:
        raw = str(text or "").strip()
        if not raw:
            return []
        variants = [raw]
        try:
            cjk = len(re.findall(r"[\u4e00-\u9fff]", raw))
            latin = len(re.findall(r"[A-Za-z]", raw))
        except Exception:
            cjk, latin = 0, 0
        # Heuristic cross-language keyword expansion (no API key required).
        if cjk >= 6 and latin <= (cjk * 2):
            terms: list[str] = []
            mapping = [
                ("单像素", "single-pixel"),
                ("压缩成像", "compressive imaging"),
                ("压缩感知", "compressed sensing"),
                ("压缩率", "compression ratio"),
                ("测量数", "number of measurements"),
                ("采样数", "number of measurements"),
                ("采样率", "sampling rate"),
                ("重建质量", "reconstruction quality"),
                ("欠采样", "undersampling"),
                ("下奈奎斯特", "sub-Nyquist"),
                ("子奈奎斯特", "sub-Nyquist"),
                ("模式", "patterns"),
                ("图案", "patterns"),
                ("噪声", "noise"),
                ("速度", "acquisition speed"),
                ("分辨率", "resolution"),
                ("硬件", "hardware"),
            ]
            for zh, en in mapping:
                if zh in raw:
                    terms.append(en)
            if terms:
                uniq: list[str] = []
                seen: set[str] = set()
                for t in terms:
                    if t in seen:
                        continue
                    seen.add(t)
                    uniq.append(t)
                enq = " ".join(uniq[:10]).strip()
                if enq:
                    variants.append(enq)
        return variants

    global_formula_blocks = [
        dict(block)
        for block in (blocks or [])
        if isinstance(block, dict) and _is_provenance_formula_block(block)
    ]
    if not global_formula_blocks:
        global_formula_blocks = [
            dict(block)
            for block in candidate_blocks
            if isinstance(block, dict) and _is_provenance_formula_block(block)
        ]

    for idx, segment in enumerate(segments, start=1):
        seg_text = normalize_inline_markdown(str(segment.get("text") or ""))
        if len(seg_text) < 10:
            continue
        seg_kind = str(segment.get("kind") or "paragraph")
        raw_markdown = str(segment.get("raw_markdown") or segment.get("raw_text") or seg_text).strip()
        word_count = len(_LATIN_WORD_RE.findall(seg_text)) + len(_CJK_WORD_RE.findall(seg_text))
        is_formula = _is_display_formula_segment(seg_text, segment_kind=seg_kind)
        eq_number = extract_equation_number(seg_text) if has_equation_signal(seg_text) else 0
        quoted_spans = _extract_quoted_spans(raw_markdown or seg_text, min_len=12)
        quote_anchor = _longest_quoted_span(raw_markdown or seg_text, min_len=12)
        probe_text = str(quote_anchor or seg_text).strip()
        probe_variants = _probe_variants(probe_text)
        probe_text = probe_variants[0] if probe_variants else probe_text
        used_translated_probe = False
        metrics_probe = probe_text
        summary_tags = _summary_segment_tags(seg_text) if not is_formula else set()
        prefer_kind = "equation" if is_formula else ""
        label_only_list_item = _is_label_only_list_item(seg_text, segment_kind=seg_kind)
        index_seed_block: dict | None = None
        if is_formula:
            index_seed_block, _ = _select_equation_index_binding(
                {
                    "text": seg_text,
                    "raw_markdown": raw_markdown,
                    "anchor_text": seg_text,
                    "equation_number": eq_number,
                },
                block_lookup=block_lookup,
                equation_index_rows=equation_index_rows,
            )
        base_blocks = candidate_blocks
        if (not is_formula) and (str(seg_kind).strip().lower() == "blockquote" or bool(quote_anchor)):
            base_blocks = blocks_for_match
        if is_formula and global_formula_blocks:
            base_blocks = global_formula_blocks
        if is_formula:
            rank_limit = 10
        elif summary_tags:
            rank_limit = max(12, min(24, len(base_blocks or [])))
        else:
            rank_limit = 8 if quote_anchor else 5
        quote_seed_block: dict | None = None
        quote_seed_quote = ""
        if (not is_formula) and (not label_only_list_item) and (str(seg_kind).strip().lower() == "blockquote" or bool(quote_anchor)):
            quote_seed_block, quote_seed_quote = _select_quote_claim_binding(
                {
                    "kind": seg_kind,
                    "text": seg_text,
                    "raw_markdown": raw_markdown,
                    "anchor_text": quote_anchor or seg_text,
                    "evidence_quote": quote_anchor or seg_text,
                },
                block_lookup=block_lookup,
            )
        ranked = []
        if not label_only_list_item:
            ranked = match_source_blocks(
                base_blocks,
                snippet=probe_text,
                prefer_kind=prefer_kind,
                target_number=eq_number,
                limit=rank_limit,
                score_floor=(0.12 if summary_tags else None),
            )
        # Cross-language fallback: if the original probe is CJK-heavy and lexical matching fails,
        # retry with an English keyword expansion probe.
        if (not is_formula) and (not label_only_list_item) and (not ranked) and len(probe_variants) >= 2:
            probe_en = str(probe_variants[1] or "").strip()
            heading_hint = "compressed sensing" if "compressed sensing" in probe_en.lower() else ""
            # Use the full-document block set for translated keyword probes. Retrieval-derived candidate pools can
            # miss the right section entirely for cross-language questions.
            ranked = match_source_blocks(
                blocks_for_match or base_blocks,
                snippet=probe_en,
                heading_path=heading_hint,
                prefer_kind="",
                target_number=0,
                limit=max(rank_limit, 10),
                score_floor=0.08,
            )
            if ranked:
                used_translated_probe = True
                metrics_probe = probe_en or metrics_probe
        if (not ranked) and (not is_formula) and (not label_only_list_item) and quote_anchor and base_blocks is not candidate_blocks:
            ranked = match_source_blocks(
                candidate_blocks,
                snippet=probe_text,
                prefer_kind="",
                target_number=0,
                limit=6,
            )
        if is_formula and (not ranked):
            ranked = match_source_blocks(
                candidate_blocks,
                snippet=seg_text,
                prefer_kind="equation",
                target_number=eq_number,
                limit=10,
            )
        if is_formula and isinstance(index_seed_block, dict):
            seed_block_id = str(index_seed_block.get("block_id") or "").strip()
            ranked = [
                {"score": (2.8 if eq_number > 0 else 1.8), "block": index_seed_block}
            ] + [
                row
                for row in ranked
                if str(((row or {}).get("block") or {}).get("block_id") or "").strip() != seed_block_id
            ]
        if is_formula:
            ranked_formula = []
            ranked_other = []
            for row in ranked:
                block0 = row.get("block")
                if isinstance(block0, dict) and _is_provenance_formula_block(block0):
                    score = float(row.get("score") or 0.0)
                    formula_text = str(block0.get("text") or "")
                    formula_tok = _formula_token_overlap_score(seg_text, formula_text)
                    formula_char = _formula_char_similarity(seg_text, formula_text)
                    score += (0.92 * formula_tok) + (0.65 * formula_char)
                    if eq_number > 0:
                        try:
                            if int(block0.get("number") or 0) == int(eq_number):
                                score += 1.15
                        except Exception:
                            pass
                    ranked_formula.append(
                        {
                            "score": score,
                            "block": block0,
                            "formula_tok": formula_tok,
                            "formula_char": formula_char,
                        }
                    )
                else:
                    ranked_other.append(row)
            ranked_formula.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
            if eq_number <= 0 and ranked_formula:
                top_tok = float(ranked_formula[0].get("formula_tok") or 0.0)
                top_char = float(ranked_formula[0].get("formula_char") or 0.0)
                if top_tok < 0.24 and top_char < 0.42:
                    ranked_formula = []
            ranked = ranked_formula + ([] if ranked_formula else ranked_other)
        else:
            ranked_text = []
            ranked_formula = []
            for row in ranked:
                block0 = row.get("block")
                if isinstance(block0, dict) and _is_provenance_formula_block(block0):
                    ranked_formula.append(row)
                else:
                    ranked_text.append(row)
            ranked = ranked_text + ranked_formula

        segment_mapping_source = "fast"
        if isinstance(quote_seed_block, dict):
            quote_seed_id = str(quote_seed_block.get("block_id") or "").strip()
            if quote_seed_id:
                ranked = [
                    {
                        "score": 3.4,
                        "block": quote_seed_block,
                        "support_score": 1.0,
                        "quote_score": 1.0,
                        "support_quote": str(quote_seed_quote or "").strip()
                        or _best_evidence_quote(quote_anchor or seg_text, quote_seed_block),
                        "heading_adjust": 0.0,
                        "generic_heading": False,
                        "summary_adjust": 0.0,
                    }
                ] + [
                    row
                    for row in ranked
                    if str(((row or {}).get("block") or {}).get("block_id") or "").strip() != quote_seed_id
                ]
                segment_mapping_source = "quote_exact"
        chosen_ids: list[str] = []
        llm_picked_ids: list[str] = []
        best_score = float(ranked[0].get("score") or 0.0) if ranked else 0.0
        second_score = float(ranked[1].get("score") or 0.0) if len(ranked) > 1 else 0.0
        score_gap = best_score - second_score

        formula_needs_llm = bool(
            is_formula and (
                (eq_number > 0 and score_gap < 0.18)
                or (eq_number <= 0 and ((best_score < 1.55) or (score_gap < 0.26)))
            )
        )
        if (
            llm_picker is not None
            and llm_calls_used < llm_max_calls
            and len(ranked) >= 2
            and segment_mapping_source != "quote_exact"
            and (formula_needs_llm or ((best_score < 0.98) and (score_gap < 0.14)))
        ):
            llm_ids = _pick_blocks_with_llm(
                ds=llm_picker,
                segment_text=probe_text,
                segment_kind=seg_kind,
                is_formula_segment=is_formula,
                candidate_rows=ranked[:6],
                max_pick=(2 if is_formula else 1),
            )
            llm_calls_used += 1
            if llm_ids:
                llm_picked_ids = [str(bid or "").strip() for bid in llm_ids if str(bid or "").strip()]
                by_id = {
                    str((row.get("block") or {}).get("block_id") or "").strip(): row
                    for row in ranked
                    if isinstance(row.get("block"), dict)
                }
                boosted: list[dict] = []
                consumed: set[str] = set()
                for bid in llm_ids:
                    row = by_id.get(bid)
                    if not isinstance(row, dict):
                        continue
                    block0 = row.get("block")
                    if not isinstance(block0, dict):
                        continue
                    consumed.add(bid)
                    boosted.append({
                        "score": float(row.get("score") or 0.0) + 1.25,
                        "block": block0,
                    })
                for row in ranked:
                    block0 = row.get("block")
                    if not isinstance(block0, dict):
                        continue
                    bid = str(block0.get("block_id") or "").strip()
                    if bid in consumed:
                        continue
                    boosted.append(row)
                ranked = boosted
                best_score = float(ranked[0].get("score") or 0.0) if ranked else best_score
                segment_mapping_source = "llm_refined"

        primary_support_metrics: dict[str, float | str | bool] = {
            "quote": "",
            "quote_score": 0.0,
            "support_score": 0.0,
            "heading_adjust": 0.0,
            "generic_heading": False,
            "summary_adjust": 0.0,
        }
        # For cross-language paper-guide answers, the lexical support metrics can be unreliable.
        # When an LLM has already picked the most relevant block(s), avoid rescoring that may
        # mistakenly penalize the correct match.
        if (not is_formula) and ranked and segment_mapping_source not in {"llm_refined", "quote_exact"}:
            rescored: list[dict] = []
            for row in ranked:
                block0 = row.get("block")
                if not isinstance(block0, dict):
                    continue
                metrics = _block_support_metrics(metrics_probe, block0)
                summary_adjust = _summary_block_adjustment(seg_text, block0)
                capped_base = min(float(row.get("score") or 0.0), 1.32)
                final_score = capped_base
                final_score += 0.96 * float(metrics.get("support_score") or 0.0)
                final_score += float(metrics.get("heading_adjust") or 0.0)
                final_score += summary_adjust
                rescored.append(
                    {
                        "score": final_score,
                        "block": block0,
                        "support_score": float(metrics.get("support_score") or 0.0),
                        "quote_score": float(metrics.get("quote_score") or 0.0),
                        "support_quote": str(metrics.get("quote") or ""),
                        "heading_adjust": float(metrics.get("heading_adjust") or 0.0),
                        "generic_heading": bool(metrics.get("generic_heading")),
                        "summary_adjust": float(summary_adjust),
                    }
                )
            rescored.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
            ranked = rescored
            best_score = float(ranked[0].get("score") or 0.0) if ranked else 0.0
            second_score = float(ranked[1].get("score") or 0.0) if len(ranked) > 1 else 0.0
            score_gap = best_score - second_score

        min_score = 0.44 if is_formula else (0.34 if used_translated_probe else 0.63)
        dynamic_floor = max(min_score, best_score - (0.14 if is_formula else 0.10))
        keep_limit = 2
        if llm_picked_ids:
            for block_id in llm_picked_ids:
                block = block_lookup.get(str(block_id or "").strip())
                if not isinstance(block, dict):
                    continue
                bid = str(block.get("block_id") or "").strip()
                if (not bid) or (bid in chosen_ids):
                    continue
                chosen_ids.append(bid)
                _ensure_provenance_block_entry(block_map, block)
                if len(chosen_ids) >= keep_limit:
                    break
            if chosen_ids and best_score <= 0.0:
                best_score = 1.0
        else:
            for row in ranked:
                score = float(row.get("score") or 0.0)
                block = row.get("block")
                if not isinstance(block, dict):
                    continue
                block_id = str(block.get("block_id") or "").strip()
                if not block_id:
                    continue
                block_is_formula = _is_provenance_formula_block(block)
                if not is_formula and block_is_formula and score < (dynamic_floor + 0.12):
                    continue
                if not is_formula:
                    support_score = float(row.get("support_score") or 0.0)
                    quote_score = float(row.get("quote_score") or 0.0)
                    heading_adjust = float(row.get("heading_adjust") or 0.0)
                    generic_heading = bool(row.get("generic_heading"))
                    summary_adjust = float(row.get("summary_adjust") or 0.0)
                    if summary_tags:
                        if support_score < 0.18 and summary_adjust < 0.60:
                            continue
                        if generic_heading and support_score < 0.42 and summary_adjust < 0.60:
                            continue
                    else:
                        if support_score < 0.24:
                            continue
                        if generic_heading and support_score < 0.42:
                            continue
                    if quote_score < 0.18 and heading_adjust < -0.10:
                        continue
                    if summary_tags and summary_adjust <= -0.48 and support_score < 0.58:
                        continue
                if score < dynamic_floor:
                    continue
                if block_id in chosen_ids:
                    continue
                chosen_ids.append(block_id)
                _ensure_provenance_block_entry(block_map, block)
                if len(chosen_ids) == 1:
                    primary_support_metrics = {
                        "quote": str(row.get("support_quote") or ""),
                        "quote_score": float(row.get("quote_score") or 0.0),
                        "support_score": float(row.get("support_score") or 0.0),
                        "heading_adjust": float(row.get("heading_adjust") or 0.0),
                        "generic_heading": bool(row.get("generic_heading")),
                        "summary_adjust": float(row.get("summary_adjust") or 0.0),
                    }
                if len(chosen_ids) >= keep_limit:
                    break

        # Short result bullets (for example, "Baseline: 40.30 dB") can be
        # too terse for the general prose scorer even when every distinctive
        # token appears in one table block. Bind that exact numeric/name pair
        # deterministically so citations stay on the result bullet itself.
        if str(seg_kind or "").strip().lower() == "list_item":
            raw_segment = str(seg_text or "")
            claim_prefix, numeric_terms = _extract_short_result_claim(raw_segment)
            word_terms = _table_label_terms(claim_prefix)
            all_metric_terms = _table_metric_terms(claim_prefix)
            metric_terms = sorted(all_metric_terms)
            if len(all_metric_terms) > 1:
                ordered_metrics = [
                    _TABLE_METRIC_ALIASES[component]
                    for term in word_terms
                    for component in term.split("_")
                    if component in _TABLE_METRIC_ALIASES
                    and _TABLE_METRIC_ALIASES[component] in all_metric_terms
                ]
                if ordered_metrics:
                    metric_terms = [ordered_metrics[-1]]
                if "of" in word_terms:
                    of_index = word_terms.index("of")
                    metrics_before_of = [
                        _TABLE_METRIC_ALIASES[component]
                        for term in word_terms[:of_index]
                        for component in term.split("_")
                        if component in _TABLE_METRIC_ALIASES
                        and _TABLE_METRIC_ALIASES[component] in all_metric_terms
                    ]
                    metrics_after_of = [
                        _TABLE_METRIC_ALIASES[component]
                        for term in word_terms[of_index + 1 :]
                        for component in term.split("_")
                        if component in _TABLE_METRIC_ALIASES
                        and _TABLE_METRIC_ALIASES[component] in all_metric_terms
                    ]
                    if metrics_before_of and metrics_after_of:
                        metric_terms = [metrics_before_of[-1]]
            axis_terms = sorted(_table_axis_terms(raw_segment))
            excluded_number_terms = _axis_number_terms(axis_terms)
            excluded_number_terms.update(_table_metric_number_terms(claim_prefix))
            excluded_metric_terms = set(metric_terms)
            if len(all_metric_terms) == 1:
                excluded_metric_terms.update(
                    _TABLE_METRIC_ALIASES[component]
                    for term in word_terms
                    for component in term.split("_")
                    if component in _TABLE_METRIC_ALIASES
                )
            name_terms = sorted(
                _normalize_table_subject_terms(
                    [
                        term
                        for term in word_terms
                        if (
                            len(term) >= 3
                            or term == "y"
                            or term.startswith("#")
                            or re.match(r"\d+[a-z]", term)
                        )
                        and term not in _SHORT_RESULT_NON_SUBJECT_TERMS
                    ],
                    excluded_metric_terms=excluded_metric_terms,
                    excluded_number_terms=excluded_number_terms,
                )
            )
            exact_block_rows: list[tuple[float, dict]] = []
            table_blocks_seen = False
            structured_numeric_claim = bool(
                numeric_terms and (name_terms or metric_terms)
            )
            allow_exact_table_claim = bool(
                numeric_terms
                and name_terms
                and (metric_terms or len(name_terms) == 1)
            )
            primary_selected_block = block_lookup.get(chosen_ids[0]) if chosen_ids else {}
            selected_table_match = (
                str((primary_selected_block or {}).get("kind") or "").strip().lower()
                == "table"
            )
            for block0 in blocks or blocks_for_match or []:
                if not isinstance(block0, dict):
                    continue
                block_kind = str(block0.get("kind") or "").strip().lower()
                if block_kind != "table":
                    continue
                table_blocks_seen = True
                if not allow_exact_table_claim:
                    continue
                raw_block_text = str(block0.get("raw_text") or block0.get("text") or "")
                if not _table_has_name_value_pair(
                    raw_block_text,
                    name_terms=name_terms,
                    numeric_terms=numeric_terms,
                    metric_terms=metric_terms,
                    axis_terms=axis_terms,
                ):
                    continue
                score = (
                    2.8
                    + (0.35 * len(name_terms))
                    + (0.25 * len(metric_terms))
                    + (0.20 * len(axis_terms))
                )
                exact_block_rows.append((score, block0))
            if len(exact_block_rows) == 1:
                exact_block_rows.sort(key=lambda item: item[0], reverse=True)
                exact_score, exact_block = exact_block_rows[0]
                exact_block_id = str(exact_block.get("block_id") or "").strip()
                if exact_block_id:
                    chosen_ids = [exact_block_id]
                    _ensure_provenance_block_entry(block_map, exact_block)
                    exact_quote = str(exact_block.get("raw_text") or exact_block.get("text") or "").strip()
                    primary_support_metrics = {
                        "quote": exact_quote[:900],
                        "quote_score": 1.0,
                        "support_score": 1.0,
                        "heading_adjust": 0.0,
                        "generic_heading": False,
                        "summary_adjust": 0.0,
                    }
                    best_score = max(best_score, exact_score)
                    segment_mapping_source = "short_list_exact"
            elif (
                structured_numeric_claim
                and table_blocks_seen
                and selected_table_match
            ):
                # A numeric table claim that fails coordinate validation (or
                # matches multiple tables) must not inherit an earlier fuzzy
                # table choice with full direct-evidence semantics.
                chosen_ids = []
                primary_support_metrics = {
                    "quote": "",
                    "quote_score": 0.0,
                    "support_score": 0.0,
                    "heading_adjust": 0.0,
                    "generic_heading": False,
                    "summary_adjust": 0.0,
                }
                best_score = 0.0
                segment_mapping_source = "short_list_rejected"

        if is_formula and not chosen_ids:
            eq_ranked = match_source_blocks(
                global_formula_blocks or blocks,
                snippet=seg_text,
                prefer_kind="equation",
                target_number=eq_number,
                limit=8,
            )
            eq_ranked2: list[dict] = []
            for row in eq_ranked:
                block = row.get("block")
                if not isinstance(block, dict):
                    continue
                if not _is_provenance_formula_block(block):
                    continue
                formula_text = str(block.get("text") or "")
                formula_tok = _formula_token_overlap_score(seg_text, formula_text)
                formula_char = _formula_char_similarity(seg_text, formula_text)
                score = float(row.get("score") or 0.0)
                score += (0.88 * formula_tok) + (0.62 * formula_char)
                if eq_number > 0:
                    try:
                        if int(block.get("number") or 0) == int(eq_number):
                            score += 1.1
                    except Exception:
                        pass
                eq_ranked2.append(
                    {
                        "score": score,
                        "block": block,
                        "formula_tok": formula_tok,
                        "formula_char": formula_char,
                    }
                )
            eq_ranked2.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
            if eq_number <= 0 and eq_ranked2:
                top_tok = float(eq_ranked2[0].get("formula_tok") or 0.0)
                top_char = float(eq_ranked2[0].get("formula_char") or 0.0)
                if top_tok < 0.24 and top_char < 0.42:
                    eq_ranked2 = []
            eq_best = float(eq_ranked2[0].get("score") or 0.0) if eq_ranked2 else 0.0
            eq_floor = max(0.24, eq_best - 0.26)
            for row in eq_ranked2:
                score = float(row.get("score") or 0.0)
                block = row.get("block")
                if not isinstance(block, dict):
                    continue
                block_id = str(block.get("block_id") or "").strip()
                if (not block_id) or (score < eq_floor) or (block_id in chosen_ids):
                    continue
                chosen_ids.append(block_id)
                _ensure_provenance_block_entry(block_map, block)
                if len(chosen_ids) >= 2:
                    break
            if chosen_ids:
                best_score = max(best_score, eq_best)
        if is_formula and (not chosen_ids) and word_count >= 10:
            prose_ranked = match_source_blocks(
                blocks,
                snippet=seg_text,
                prefer_kind="",
                target_number=0,
                limit=6,
            )
            prose_floor = 0.5
            for row in prose_ranked:
                score = float(row.get("score") or 0.0)
                block = row.get("block")
                if not isinstance(block, dict):
                    continue
                if _is_provenance_formula_block(block):
                    continue
                block_id = str(block.get("block_id") or "").strip()
                if (not block_id) or (score < prose_floor):
                    continue
                chosen_ids.append(block_id)
                _ensure_provenance_block_entry(block_map, block)
                if len(chosen_ids) >= 2:
                    break
            if chosen_ids:
                best_score = max(best_score, float(prose_ranked[0].get("score") or 0.0))

        evidence_mode = "direct" if chosen_ids else "synthesis"
        snippet_aliases = _segment_snippet_aliases(seg_text)
        for quote_span in quoted_spans:
            key = normalize_match_text(quote_span)
            if (not key) or (key in snippet_aliases):
                continue
            snippet_aliases.append(key[:360])
            if len(snippet_aliases) >= 8:
                break
        primary_block_id = str(chosen_ids[0] or "").strip() if chosen_ids else ""
        support_block_ids = [str(item or "").strip() for item in chosen_ids[1:] if str(item or "").strip()]
        primary_block = block_lookup.get(primary_block_id) if primary_block_id else None
        if primary_block and (not is_formula) and segment_mapping_source not in {"llm_refined", "quote_exact", "short_list_exact"} and (not used_translated_probe):
            support_score = float(primary_support_metrics.get("support_score") or 0.0)
            generic_heading = bool(primary_support_metrics.get("generic_heading"))
            summary_adjust = float(primary_support_metrics.get("summary_adjust") or 0.0)
            reject_primary = False
            if summary_tags:
                if support_score < 0.18 and summary_adjust < 0.60:
                    reject_primary = True
                if generic_heading and support_score < 0.42 and summary_adjust < 0.60:
                    reject_primary = True
            elif support_score < 0.24 or (generic_heading and support_score < 0.42):
                reject_primary = True
            if reject_primary:
                chosen_ids = []
                primary_block_id = ""
                support_block_ids = []
                primary_block = None
                evidence_mode = "synthesis"
                primary_support_metrics = {
                    "quote": "",
                    "quote_score": 0.0,
                    "support_score": 0.0,
                    "heading_adjust": 0.0,
                    "generic_heading": False,
                    "summary_adjust": 0.0,
                }
        primary_anchor_id = str((primary_block or {}).get("anchor_id") or "").strip()
        primary_heading_path = str((primary_block or {}).get("heading_path") or "").strip()
        evidence_quote = str(primary_support_metrics.get("quote") or "")
        if (not evidence_quote) and primary_block:
            evidence_quote = _best_evidence_quote(probe_text, primary_block)
        evidence_confidence = round(best_score, 4) if chosen_ids else 0.0
        mapping_quality = round(float(primary_support_metrics.get("support_score") or 0.0), 4) if chosen_ids else 0.0
        claim_meta = _segment_claim_meta(
            segment_text=seg_text,
            raw_markdown=raw_markdown,
            segment_kind=seg_kind,
            evidence_mode=evidence_mode,
            primary_block=primary_block,
            evidence_quote=evidence_quote,
            mapping_quality=mapping_quality,
        )
        segments_out.append(
            {
                "segment_id": f"seg_{idx:03d}",
                "segment_index": idx,
                "kind": seg_kind,
                "segment_type": _segment_type_from_text(seg_text, segment_kind=seg_kind),
                "text": seg_text,
                "raw_markdown": raw_markdown[:4000],
                "snippet_key": str(segment.get("snippet_key") or normalize_match_text(seg_text[:360])),
                "snippet_aliases": snippet_aliases,
                "evidence_mode": evidence_mode,
                "evidence_block_ids": chosen_ids,
                "primary_block_id": primary_block_id,
                "primary_anchor_id": primary_anchor_id,
                "primary_heading_path": primary_heading_path,
                "support_block_ids": support_block_ids,
                "evidence_quote": evidence_quote,
                "evidence_confidence": evidence_confidence,
                "mapping_quality": mapping_quality,
                "mapping_source": segment_mapping_source,
                "claim_type": str(claim_meta.get("claim_type") or "").strip(),
                "must_locate": bool(claim_meta.get("must_locate")),
                "anchor_kind": str(claim_meta.get("anchor_kind") or "").strip(),
                "anchor_text": str(claim_meta.get("anchor_text") or "").strip()[:900],
                "equation_number": int(claim_meta.get("equation_number") or 0),
                "support_slot_claim_type": str(claim_meta.get("claim_type") or "").strip()
                if str(claim_meta.get("claim_type") or "").strip().lower() == "figure_panel"
                else "",
                "support_slot_figure_number": int(claim_meta.get("figure_number") or 0)
                if str(claim_meta.get("claim_type") or "").strip().lower() == "figure_panel"
                else 0,
                "support_slot_panel_letters": list(claim_meta.get("panel_letters") or [])
                if str(claim_meta.get("claim_type") or "").strip().lower() == "figure_panel"
                else [],
            }
        )

    def _append_global_fallback_segment_if_needed(current_segments: list[dict]) -> list[dict]:
        # Fallback: if we failed to bind any segment to a direct evidence block, create a single coarse
        # locate entry so the UI can still jump into the most relevant section of the paper.
        has_any_direct = any(
            isinstance(seg, dict)
            and str(seg.get("evidence_mode") or "").strip().lower() == "direct"
            and bool(list(seg.get("evidence_block_ids") or []))
            for seg in (current_segments or [])
        )
        if has_any_direct or not blocks_for_match:
            return current_segments
        probe_base = normalize_inline_markdown(str(answer or "")).strip()
        if len(probe_base) > 1600:
            probe_base = probe_base[:1600]
        best_row: dict | None = None
        best_probe = ""
        for probe in (_probe_variants(probe_base) or [probe_base]):
            p = str(probe or "").strip()
            if not p:
                continue
            rows = match_source_blocks(
                blocks_for_match,
                snippet=p,
                prefer_kind="",
                target_number=0,
                limit=1,
                score_floor=0.06,
            )
            if not rows:
                continue
            row0 = rows[0]
            score0 = float(row0.get("score") or 0.0)
            if (best_row is None) or (score0 > float(best_row.get("score") or 0.0)):
                best_row = row0
                best_probe = p
        if isinstance(best_row, dict) and isinstance(best_row.get("block"), dict):
            fb_block = dict(best_row.get("block") or {})
            fb_block_id = str(fb_block.get("block_id") or "").strip()
            if fb_block_id:
                _ensure_provenance_block_entry(block_map, fb_block)
                fb_kind = str(fb_block.get("kind") or "").strip().lower()
                fb_anchor_kind = "equation" if fb_kind == "equation" else ("figure" if fb_kind == "figure" else "sentence")
                fb_heading_path = str(fb_block.get("heading_path") or "").strip()
                fb_anchor_id = str(fb_block.get("anchor_id") or "").strip()
                fb_quote = _best_evidence_quote(best_probe or probe_base, fb_block)[:900]
                fb_text = fb_quote or str(fb_block.get("text") or "").strip()
                if len(fb_text) > 900:
                    fb_text = fb_text[:900]
                fb_index = int(len(current_segments) + 1)
                return list(current_segments or []) + [
                    {
                        "segment_id": f"seg_{fb_index:03d}",
                        "segment_index": fb_index,
                        "kind": "paragraph",
                        "segment_type": _segment_type_from_text(fb_text, segment_kind="paragraph"),
                        "text": fb_text,
                        "raw_markdown": fb_text,
                        "snippet_key": normalize_match_text(fb_text[:360]),
                        "snippet_aliases": [],
                        "evidence_mode": "direct",
                        "evidence_block_ids": [fb_block_id],
                        "primary_block_id": fb_block_id,
                        "primary_anchor_id": fb_anchor_id,
                        "primary_heading_path": fb_heading_path,
                        "support_block_ids": [],
                        "evidence_quote": fb_quote,
                        "evidence_confidence": round(float(best_row.get("score") or 0.0), 4),
                        "mapping_quality": 0.0,
                        "mapping_source": "fallback_global",
                        "claim_type": "evidence_note_claim",
                        "must_locate": False,
                        "anchor_kind": fb_anchor_kind,
                        "anchor_text": fb_quote or fb_text,
                        "equation_number": int(fb_block.get("number") or 0) if fb_kind == "equation" else 0,
                    }
                ]
        return current_segments

    # If support slots are present, they can still bind segments to concrete blocks after the initial fast pass,
    # so defer the coarse fallback until after support resolution has had a chance to attach exact anchors.
    if not list(support_resolution or []):
        segments_out = _append_global_fallback_segment_if_needed(segments_out)

    if llm_calls_used > 0:
        mapping_mode = "llm_refined"
    segments_with_policy = _apply_provenance_required_coverage_contract(
        segments_out,
        block_lookup=block_lookup,
        equation_index_rows=equation_index_rows,
        figure_index_rows=figure_index_rows,
    )
    segments_with_policy = _backfill_segment_primary_blocks_from_anchor_lookup(
        segments_with_policy,
        block_lookup=block_lookup,
        anchor_lookup_by_anchor_id=anchor_lookup_by_anchor_id,
    )
    segments_with_policy = _annotate_segments_with_support_resolution(
        segments_with_policy,
        support_resolution=support_resolution,
        block_lookup=block_lookup,
        anchor_lookup_by_anchor_id=anchor_lookup_by_anchor_id,
    )
    segments_with_policy = _backfill_segment_primary_blocks_from_anchor_lookup(
        segments_with_policy,
        block_lookup=block_lookup,
        anchor_lookup_by_anchor_id=anchor_lookup_by_anchor_id,
    )
    segments_with_policy = _append_global_fallback_segment_if_needed(segments_with_policy)
    segments_hardened, contract_meta = _apply_provenance_strict_identity_contract(segments_with_policy)
    segments_hardened = [
        _canonicalize_support_segment_heading(seg)
        if isinstance(seg, dict)
        else seg
        for seg in list(segments_hardened or [])
    ]
    segments_hardened = _annotate_provenance_hit_levels(segments_hardened)
    for seg in segments_hardened:
        if not isinstance(seg, dict):
            continue
        block_ids = _dedupe_str_items(
            [str(seg.get("primary_block_id") or "").strip()]
            + list(seg.get("support_block_ids") or [])
            + list(seg.get("evidence_block_ids") or [])
        )
        for block_id in block_ids:
            block = block_lookup.get(str(block_id or "").strip())
            if isinstance(block, dict):
                _ensure_provenance_block_entry(block_map, block)
    if not normalized_primary_evidence:
        normalized_primary_evidence = _primary_evidence_from_provenance_segments(
            segments=segments_hardened,
            block_lookup=block_lookup,
            source_path=source_path,
            source_name=str(bound_source_name or Path(source_path).name or "").strip(),
        )

    out = {
        "version": int(_PAPER_GUIDE_PROVENANCE_SCHEMA_VERSION),
        "source_path": source_path,
        "source_name": str(bound_source_name or Path(source_path).name or "").strip(),
        "md_path": str(md_path),
        "doc_id": str(blocks[0].get("doc_id") or ""),
        "segments": segments_hardened,
        "block_map": block_map,
        "status": "ready",
        "candidate_block_count": len(candidate_blocks),
        "mapping_mode": mapping_mode,
        "pool_mode": pool_mode,
        "llm_rerank_enabled": bool(llm_rerank),
        "llm_rerank_calls": int(llm_calls_used),
        **contract_meta,
    }
    if normalized_primary_evidence:
        out["primary_evidence"] = dict(normalized_primary_evidence)
    return out
