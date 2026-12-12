from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal
from typing import Any

# Strip citations [1], [1, 2], [1-3], [R1], and structural identifiers (Fig. 2, Table 1, Eq. (3), Section 4)
_CITATION_BRACKET_RE = re.compile(r"\[(?:R?\d+(?:\s*[-–,]\s*R?\d+)*)\]", flags=re.I)
_STRUCTURAL_REF_RE = re.compile(
    r"(?i)\b(?:fig(?:ure)?s?|tab(?:le)?s?|eq(?:uation)?s?|sec(?:tion)?s?|alg(?:orithm)?s?|ref(?:erence)?s?|appendix|supp(?:lement)?)\.?\s*\(?\s*s?\d+[a-z]?\s*\)?"
    r"|(?:图|表|公式|第)\s*\d+\s*(?:页|节|章|步|项|个|篇|种|次)?"
)
_EQUATION_PAREN_RE = re.compile(r"\(\s*\d{1,3}[a-z]?\s*\)")

# Prefix indicating approximate bound / inequality rather than an exact asserted figure
_APPROX_OR_BOUND_PREFIX_RE = re.compile(
    r"(?:[<>≤≥~≈±]|less\s+than|more\s+than|greater\s+than|fewer\s+than|under|over|above|below|"
    r"at\s+least|at\s+most|up\s+to|roughly|approximately|around|about|"
    r"低于|高于|小于|大于|超过|不足|不少于|不超过|约|大约|近)\s*$",
    flags=re.I,
)

# Keep unit spellings in one place for both claim and source normalization.
_TIME_SCALES = {
    alias: 10.0**exponent
    for exponent, names in (
        (0, "seconds second secs sec s 秒"),
        (-3, "milliseconds millisecond ms 毫秒"),
        (-6, "microseconds microsecond us μs µs 微秒"),
        (-9, "nanoseconds nanosecond ns 纳秒"),
        (-12, "picoseconds picosecond ps 皮秒"),
        (-15, "femtoseconds femtosecond fs 飞秒"),
    )
    for alias in names.split()
}

# Explicit physical / quantitative measurement: number + unit
_MEASURED_QUANTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-])"
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"\s*"
    rf"(nm|μm|µm|um|mm|cm|db|fps|khz|mhz|ghz|hz|{'|'.join(_TIME_SCALES)}|"
    r"mw|μw|µw|uw|mj|μj|µj|uj|gflops|tflops|mflops|flops|gmacs|mmacs|macs|mparams|"
    r"%|frames\s+per\s+second)"
    r"(?![A-Za-z0-9_])",
    flags=re.I,
)

_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_])")

_UNIT_CANONICAL: dict[str, tuple[str, float]] = {
    # (dimension_family, scale_to_base)
    "nm": ("length", 1e-9),
    "um": ("length", 1e-6),
    "μm": ("length", 1e-6),
    "µm": ("length", 1e-6),
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "db": ("db", 1.0),
    "fps": ("fps", 1.0),
    "frames per second": ("fps", 1.0),
    "hz": ("freq", 1.0),
    "khz": ("freq", 1e3),
    "mhz": ("freq", 1e6),
    "ghz": ("freq", 1e9),
    **{alias: ("time", scale) for alias, scale in _TIME_SCALES.items()},
    "%": ("percent", 1.0),
    "mw": ("power", 1e-3),
    "uw": ("power", 1e-6),
    "μw": ("power", 1e-6),
    "µw": ("power", 1e-6),
    "mj": ("energy", 1e-3),
    "uj": ("energy", 1e-6),
    "μj": ("energy", 1e-6),
    "µj": ("energy", 1e-6),
    "flops": ("compute", 1.0),
    "mflops": ("compute", 1e6),
    "gflops": ("compute", 1e9),
    "tflops": ("compute", 1e12),
    "macs": ("macs", 1.0),
    "mmacs": ("macs", 1e6),
    "gmacs": ("macs", 1e9),
    "mparams": ("params", 1e6),
}

# Known experimental dataset / benchmark / sampling-regime anchors for cross-condition guard
_NAMED_CONDITION_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"SIDD|GoPro|HIDE|RealBlur(?:-[JR])?|Rain100[HL]?|Test100|Test1200|Set5|Set11|Set12|Set14|"
    r"BSD68|CBSD68|BSD100|Urban100|Manga109|Kodak24|Kodak|McMaster|DIV2K|"
    r"ImageNet|CIFAR-?100?|Fashion-MNIST|KMNIST|EMNIST|MNIST|COCO|ADE20K|"
    r"Airplants|Hotdog|Cozyroom|Lego|Ficus|"
    r"(?:CS|sampling|compression)\s*ratio\s*(?:of\s*|[:=]?\s*)?\d+(?:\.\d+)?%|"
    r"(?:采样率|压缩率)\s*(?:为\s*|[:=]?\s*)?\d+(?:\.\d+)?%"
    r")(?![A-Za-z0-9_])",
    flags=re.I,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[;\n；。！？]|(?<!\d)\.(?!\d)|\b(?:whereas|while|compared\s+with|in\s+contrast|conversely)\b|，(?:而|相比之下|但在|而在)",
    flags=re.I,
)

_COMPARISON_INTENT_RE = re.compile(
    r"(?:\b(?:compare|comparison|comparing|versus|vs\.?|differ(?:ence|s)?|trade-?offs?|pros?\s+and\s+cons?)\b|"
    r"对比|比较|相比|区别|差异|异同|优劣|各自)",
    flags=re.I,
)

_ASYMMETRY_DIMENSIONS: tuple[tuple[str, str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "psnr",
        "PSNR / 峰值信噪比",
        re.compile(r"\bpsnr\b|峰值信噪比|信噪比", flags=re.I),
        re.compile(r"\bpsnr\b|峰值信噪比|signal[- ]to[- ]noise|\bdb\b", flags=re.I),
    ),
    (
        "ssim",
        "SSIM / 结构相似性",
        re.compile(r"\bssim\b|结构相似", flags=re.I),
        re.compile(r"\bssim\b|structural\s+similarity|结构相似", flags=re.I),
    ),
    (
        "frame_rate",
        "Frame rate / FPS (帧率)",
        re.compile(r"\bfps\b|frame\s*rate|frames\s+per\s+second|帧率|帧频", flags=re.I),
        re.compile(r"\bfps\b|frame\s*rate|frames\s+per\s+second|\b\d+(?:\.\d+)?\s*k?hz\b|帧率|帧频", flags=re.I),
    ),
    (
        "resolution",
        "Spatial resolution (空间分辨率)",
        re.compile(r"spatial\s+resolution|pixel\s+resolution|\bresolution\b|空间分辨率|分辨率", flags=re.I),
        re.compile(
            r"\bresolution\b|\b\d{2,4}\s*[×x*]\s*\d{2,4}\b|lp/mm|\b\d+(?:\.\d+)?\s*(?:nm|μm|µm|um)\b|分辨率|像素",
            flags=re.I,
        ),
    ),
    (
        "depth_of_field",
        "Depth of field (景深)",
        re.compile(r"depth\s+of\s+field|\bdof\b|axial\s+range|景深", flags=re.I),
        re.compile(r"depth\s+of\s+field|\bdof\b|axial\s+range|rayleigh\s+range|景深", flags=re.I),
    ),
    (
        "latency",
        "Runtime / Latency (重建或推理耗时)",
        re.compile(
            r"\blatency\b|\bruntime\b|inference\s+time|reconstruction\s+time|耗时|推理时间|重建时间|运行时间",
            flags=re.I,
        ),
        re.compile(
            r"\blatency\b|\bruntime\b|inference\s+time|reconstruction\s+time|\b\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds)\b|耗时|推理时间|重建时间|运行时间",
            flags=re.I,
        ),
    ),
    (
        "compute",
        "Computational cost / FLOPs (算力开销)",
        re.compile(r"\b[gtm]?flops\b|\b[gm]?macs\b|computational\s+(?:cost|complexity)|算力|计算量|计算复杂度", flags=re.I),
        re.compile(r"\b[gtm]?flops\b|\b[gm]?macs\b|computational\s+(?:cost|complexity)|\bo\s*\(|算力|计算量|复杂度", flags=re.I),
    ),
    (
        "params",
        "Model parameters (参数量)",
        re.compile(r"\bparam(?:eter)?s\b|model\s+size|参数量|模型大小", flags=re.I),
        re.compile(r"\bparam(?:eter)?s\b|mparams|\b\d+(?:\.\d+)?\s*m\b|million\s+parameters|参数量|参数规模", flags=re.I),
    ),
    (
        "sampling_ratio",
        "Sampling / Compression ratio (采样率/压缩率)",
        re.compile(r"(?:cs|sampling|compression|sub-?nyquist)\s+ratio|采样率|压缩率|欠采样率", flags=re.I),
        re.compile(r"(?:cs|sampling|compression)\s+ratio|sub-?nyquist|measurement\s+rate|采样率|压缩率|测量数", flags=re.I),
    ),
    (
        "wavelength",
        "Wavelength / Spectral band (工作波长/波段)",
        re.compile(r"\bwavelengths?\b|spectral\s+(?:band|range)|工作波长|波长|波段|光谱范围", flags=re.I),
        re.compile(
            r"\bwavelengths?\b|spectral|\b\d{3,4}\s*nm\b|infrared|nir|swir|terahertz|thz|visible|波长|波段|近红外|太赫兹|可见光",
            flags=re.I,
        ),
    ),
    (
        "photobleaching",
        "Photobleaching / Phototoxicity (光漂白/光毒性)",
        re.compile(r"photobleach(?:ing)?|phototoxic(?:ity)?|光漂白|光毒性|光损伤", flags=re.I),
        re.compile(r"photobleach|phototoxic|bleaching|photon\s+budget|illumination\s+dose|光漂白|光毒性|光损伤", flags=re.I),
    ),
)


def _norm_text(raw: object) -> str:
    txt = unicodedata.normalize("NFKC", str(raw or ""))
    txt = re.sub(r"[\u2010-\u2015\u2212]", "-", txt)
    return txt


def _parse_float(raw_num: str) -> float | None:
    try:
        return float(str(raw_num).replace(",", ""))
    except Exception:
        return None


def _numbers_close(a: float, b: float, *, rel_tol: float = 0.012, abs_tol: float = 0.055) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _canonical_condition_key(raw_cond: str) -> str:
    c = _norm_text(raw_cond).lower().strip()
    m_pct = re.search(r"(\d+(?:\.\d+)?)%", c)
    if m_pct and any(k in c for k in ("ratio", "采样率", "压缩率")):
        return f"ratio:{m_pct.group(1)}%"
    return re.sub(r"[\s\-]+", "", c)


def extract_claim_measured_quantities(claim: str) -> list[tuple[float, str, str]]:
    """Return exact asserted `(numeric_value, unit_key, family)` tuples from a claim sentence."""
    cleaned = _norm_text(claim)
    cleaned = _CITATION_BRACKET_RE.sub(" ", cleaned)
    cleaned = _STRUCTURAL_REF_RE.sub(" ", cleaned)
    cleaned = _EQUATION_PAREN_RE.sub(" ", cleaned)

    out: list[tuple[float, str, str]] = []
    for m in _MEASURED_QUANTITY_RE.finditer(cleaned):
        prefix_window = cleaned[max(0, m.start() - 24) : m.start()]
        if _APPROX_OR_BOUND_PREFIX_RE.search(prefix_window):
            continue
        val = _parse_float(m.group(1))
        if val is None:
            continue
        unit_raw = re.sub(r"\s+", " ", m.group(2).lower()).strip()
        canon = _UNIT_CANONICAL.get(unit_raw)
        if canon is None:
            continue
        out.append((val, unit_raw, canon[0]))
    return out


def exact_duration_seconds(text: str) -> set[Decimal]:
    """Explicit durations expressed in seconds, excluding approximate bounds."""
    return {
        Decimal(str(value)) * Decimal(str(_TIME_SCALES[unit]))
        for value, unit, family in extract_claim_measured_quantities(text)
        if family == "time"
    }


def _evidence_supports_quantity(
    val: float,
    unit_raw: str,
    evidence_text: str,
    *,
    allow_pairwise_delta: bool = True,
) -> bool:
    ev = _norm_text(evidence_text)
    if not ev:
        return False

    # Never use a number with an explicit unit as if it were a bare table cell.
    # Convert first, in the claim's units. A fixed epsilon in SI base units can
    # make picoseconds, milliseconds and even a zero duration appear identical.
    family, scale = _UNIT_CANONICAL[unit_raw]
    typed_positions: set[int] = set()
    ev_nums: list[float] = []
    for item in _MEASURED_QUANTITY_RE.finditer(ev):
        typed_positions.add(item.start(1))
        unit = re.sub(r"\s+", " ", item[2].lower())
        spec = _UNIT_CANONICAL.get(unit)
        value = _parse_float(item[1])
        if not spec or value is None or spec[0] != family:
            continue
        converted = value * (spec[1] / scale)
        ev_nums.append(converted)
        if _numbers_close(val, converted, abs_tol=0.0, rel_tol=1e-9 if family == "time" else 0.012):
            return True

    # Unlabelled cells can inherit the unit from a table header. Keep the
    # existing ratio conversion only for unlabelled values such as 0.25.
    for m in _NUMBER_TOKEN_RE.finditer(ev):
        if m.start(1) in typed_positions:
            continue
        ev_val = _parse_float(m[1])
        if ev_val is None:
            continue
        ev_nums.append(ev_val)
        if _numbers_close(val, ev_val, abs_tol=0.0):
            return True
        if unit_raw == "%" and 0.0 < ev_val <= 1.0 and _numbers_close(val, ev_val * 100.0):
            return True

    # Legitimate arithmetic delta between two reported numbers in the same unit.
    if allow_pairwise_delta and 2 <= len(ev_nums) <= 45:
        capped = ev_nums[:45]
        for i in range(len(capped)):
            for j in range(i + 1, len(capped)):
                diff = abs(capped[i] - capped[j])
                if diff > 0 and _numbers_close(val, diff, abs_tol=0.0):
                    return True
                if unit_raw == "%" and capped[j] != 0:
                    rel_pct = abs(capped[i] - capped[j]) / abs(capped[j]) * 100.0
                    if _numbers_close(val, rel_pct):
                        return True
                if unit_raw == "%" and capped[i] != 0:
                    rel_pct2 = abs(capped[i] - capped[j]) / abs(capped[i]) * 100.0
                    if _numbers_close(val, rel_pct2):
                        return True

    return False


def _has_cross_condition_splicing(
    claim: str,
    quantities: list[tuple[float, str, str]],
    cited_evidence_texts: list[str],
) -> bool:
    """Detect when a single-condition claim splices a numeric value from a competing condition's clause/row."""
    cleaned_claim = _CITATION_BRACKET_RE.sub(" ", _norm_text(claim))
    claim_conds = {
        _canonical_condition_key(m.group(1))
        for m in _NAMED_CONDITION_RE.finditer(cleaned_claim)
        if m.group(1)
    }
    if len(claim_conds) != 1 or not quantities:
        return False
    target_cond = next(iter(claim_conds))

    # mask condition ratios so `CS ratio 10%` doesn't leave `10%` as an independent metric quantity
    cond_spans = [m.span() for m in _NAMED_CONDITION_RE.finditer(cleaned_claim)]
    non_cond_quantities: list[tuple[float, str, str]] = []
    for val, unit_raw, family in quantities:
        if f"ratio:{val:g}%" == target_cond and unit_raw == "%":
            continue
        non_cond_quantities.append((val, unit_raw, family))
    if not non_cond_quantities and cond_spans:
        return False

    cond_to_clauses: dict[str, list[str]] = {}
    unconditioned_clauses: list[str] = []
    for raw_ev in cited_evidence_texts:
        ev = _norm_text(raw_ev)
        for raw_clause in _CLAUSE_SPLIT_RE.split(ev):
            clause = raw_clause.strip()
            if not clause:
                continue
            clause_conds = {
                _canonical_condition_key(m.group(1))
                for m in _NAMED_CONDITION_RE.finditer(clause)
                if m.group(1)
            }
            if not clause_conds:
                unconditioned_clauses.append(clause)
            else:
                for ck in clause_conds:
                    cond_to_clauses.setdefault(ck, []).append(clause)

    if len(cond_to_clauses) < 2 or target_cond not in cond_to_clauses:
        return False

    target_clauses = cond_to_clauses[target_cond]
    # Ensure target_cond clauses actually contain a competing numeric value (beyond the condition name itself)
    target_has_metric_number = False
    for tcl in target_clauses:
        stripped_tcl = _NAMED_CONDITION_RE.sub(" ", tcl)
        if _NUMBER_TOKEN_RE.search(stripped_tcl):
            target_has_metric_number = True
            break
    if not target_has_metric_number:
        return False

    for val, unit_raw, _family in non_cond_quantities:
        in_target = any(
            _evidence_supports_quantity(val, unit_raw, cl, allow_pairwise_delta=False)
            for cl in target_clauses
        )
        if in_target:
            continue
        in_unconditioned = any(
            _evidence_supports_quantity(val, unit_raw, cl, allow_pairwise_delta=False)
            for cl in unconditioned_clauses
        )
        if in_unconditioned:
            continue
        in_other = any(
            _evidence_supports_quantity(val, unit_raw, cl, allow_pairwise_delta=False)
            for other_c, cls in cond_to_clauses.items()
            if other_c != target_cond
            for cl in cls
        )
        if in_other:
            return True

    return False


def check_claim_numeric_and_condition_support(
    claim: str,
    cited_evidence_texts: list[str],
) -> tuple[bool, str]:
    """Verify that explicit measured quantities in a cited claim match the cited excerpts and experimental condition.

    Returns `(True, "")` when supported or when no explicit measured quantities are asserted;
    otherwise returns `(False, "numeric_value_mismatch" | "numeric_condition_mismatch")`.
    """
    quantities = extract_claim_measured_quantities(claim)
    if not quantities:
        return True, ""

    valid_texts = [str(t or "").strip() for t in list(cited_evidence_texts or []) if str(t or "").strip()]
    combined = "\n".join(valid_texts)
    # Short stubs may omit a measurement. A stated conflicting unit still matters.
    if len(combined) < 28 and not _MEASURED_QUANTITY_RE.search(combined):
        return True, ""

    # Only a stated change may be reconstructed by subtracting two readings.
    delta = bool(re.search(
        r"\b(?:by|difference|gain|increase|decrease|reduction|improvement|delta)\b|[+Δ]|提高|提升|降低|增加|减少|差值",
        claim, re.I,
    ))
    for val, unit_raw, _family in quantities:
        if not _evidence_supports_quantity(val, unit_raw, combined, allow_pairwise_delta=delta):
            return False, "numeric_value_mismatch"

    if _has_cross_condition_splicing(claim, quantities, valid_texts):
        return False, "numeric_condition_mismatch"

    return True, ""


def _hit_doc_label_and_text(hit: dict[str, Any]) -> tuple[str, str, str]:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    src_path = str(meta.get("source_path") or hit.get("source_path") or "").strip()
    raw_name = str(
        meta.get("display_name")
        or meta.get("title")
        or meta.get("source_name")
        or hit.get("source_name")
        or src_path
    ).strip()
    if "\\" in raw_name or "/" in raw_name:
        raw_name = re.split(r"[\\/]", raw_name)[-1]
    raw_name = re.sub(r"\.(?:md|pdf)$", "", raw_name, flags=re.I).strip()
    doc_key = (src_path or raw_name).lower()

    snippets: list[str] = [
        str(hit.get("text") or ""),
        str(meta.get("parent_context_passage") or ""),
        str(meta.get("citation_plan_evidence_quote") or ""),
        str(meta.get("heading_path") or meta.get("top_heading") or ""),
    ]
    for list_key in ("ref_show_snippets", "ref_snippets", "source_passages"):
        for item in list(meta.get(list_key) or hit.get(list_key) or []):
            if str(item or "").strip():
                snippets.append(str(item))
    return doc_key, (raw_name or "Unknown Paper"), "\n".join(s for s in snippets if s)


def build_cross_paper_evidence_asymmetry_block(
    prompt: str,
    answer_hits: list[dict[str, Any]] | None,
) -> str:
    """Build an explicit disclosure guard when a multi-paper comparison has asymmetric metric coverage."""
    q = _norm_text(prompt).strip()
    hits = [h for h in list(answer_hits or []) if isinstance(h, dict)]
    if not q or len(hits) < 2 or not _COMPARISON_INTENT_RE.search(q):
        return ""

    doc_order: list[str] = []
    doc_names: dict[str, str] = {}
    doc_texts: dict[str, list[str]] = {}
    for hit in hits:
        doc_key, doc_label, text_blob = _hit_doc_label_and_text(hit)
        if not doc_key:
            continue
        if doc_key not in doc_names:
            doc_order.append(doc_key)
            doc_names[doc_key] = doc_label
            doc_texts[doc_key] = []
        if text_blob:
            doc_texts[doc_key].append(text_blob)

    if len(doc_order) < 2:
        return ""

    merged_doc_texts = {k: _norm_text("\n".join(v)) for k, v in doc_texts.items()}
    asymmetric_lines: list[str] = []
    for _dim_id, dim_label, prompt_re, evidence_re in _ASYMMETRY_DIMENSIONS:
        if not prompt_re.search(q):
            continue
        present_docs = [doc_names[k] for k in doc_order if evidence_re.search(merged_doc_texts.get(k, ""))]
        missing_docs = [doc_names[k] for k in doc_order if not evidence_re.search(merged_doc_texts.get(k, ""))]
        if present_docs and missing_docs:
            present_str = ", ".join(present_docs[:4])
            missing_str = ", ".join(missing_docs[:4])
            asymmetric_lines.append(
                f"- {dim_label}: found in [{present_str}]; NOT reported in current retrieved excerpts for [{missing_str}]."
            )

    if not asymmetric_lines:
        return ""

    return (
        "CROSS-PAPER EVIDENCE ASYMMETRY GUARD:\n"
        "Asymmetric evidence coverage was detected across the compared papers for requested dimensions:\n"
        + "\n".join(asymmetric_lines)
        + "\nRule: Do NOT guess, extrapolate, or backfill missing metrics from model prior knowledge for papers "
        "whose retrieved excerpts do not report that dimension. Explicitly state that the current retrieved excerpts "
        "for that paper do not report the metric (distinguishing 'not reported in retrieved excerpts' from 'absent in the full paper')."
    )
