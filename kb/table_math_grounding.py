from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from kb.table_index import parse_markdown_table

_HIGHER_IS_BETTER_RE = re.compile(
    r"(?:↑|\bhigher\s+is\s+better\b|"
    r"\b(?:psnr|ssim|ms-ssim|accuracy|acc|f1|map|ap|ar|iou|miou|auc|recall|precision|fps|throughput|snr|bleu|rouge)\b|"
    r"准确率|精确率|召回率|帧率|信噪比|吞吐量)",
    flags=re.I,
)
_LOWER_IS_BETTER_RE = re.compile(
    r"(?:↓|\blower\s+is\s+better\b|"
    r"\b(?:lpips|rmse|mse|mae|fid|wer|cer|per|error|err|loss|latency|runtime|time|params?|mparams?|[gtm]?flops|[gm]?macs)\b|"
    r"误差|错误率|损失|耗时|延迟|推理时间|重建时间|参数量|计算量)",
    flags=re.I,
)
_LEADING_NUM_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_TABLE_METRIC_CHUNK_RE = re.compile(
    r"^(?P<prefix>Table\s+\d+[^:]*|Table\s+data[^:]*?)\.\s+"
    r"(?P<metric>[^:()\n]+?)(?:\s*\((?P<dir>higher is better|lower is better)\))?:\s+"
    r"(?P<pairs>.+)$",
    flags=re.I,
)
_MD_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")

_EQUATION_QUERY_RE = re.compile(
    r"(?:公式|方程|推导|符号|变量|物理意义|物理含义|含义|表达式|式\s*\(?\s*\d+\s*\)?|"
    r"\beq(?:uation)?s?\b|\bformulae?\b|\bderivation\b|\bsymbols?\b|\bvariables?\b|\bnotation\b|\bdenotes?\b)",
    flags=re.I,
)

# `$sym$ denotes/represents/is ...` (allows inline math like `$i^{th}$` inside meaning while stopping before `, $next$ is/denotes`)
_EN_SYM_DEF_RE = re.compile(
    r"\$([^$\n]{1,44})\$\s*(?:,\s*)?"
    r"(?:denotes?|represents?|is\s+defined\s+as|stands\s+for|indicates?|refers?\s+to|is\s+the|is\s+a|is\s+an|are\s+the|be\s+the|is(?=\s+[a-z]{3,}))\s+"
    r"((?:(?![.;\n]|,\s*(?:and\s+)?\$[^$\n]{1,44}\$\s*(?:,\s*)?(?:denotes?|represents?|is\b|are\b|stands\s+for|indicates?|refers?\s+to)).){4,140})",
    flags=re.I,
)
# `where/with <meaning> $sym$`
_EN_REV_SYM_DEF_RE = re.compile(
    r"\b(?:where|with|let|given)\s+(?:the\s+|a\s+|an\s+)?"
    r"([A-Za-z][A-Za-z0-9\-\s]{3,58}?)\s+\$([^$\n]{1,36})\$",
    flags=re.I,
)
# Chinese `$sym$ 表示/代表/为 ...`
_ZH_SYM_DEF_RE = re.compile(
    r"\$([^$\n]{1,44})\$\s*(?:表示|代表|定义为|记为|对应|是指|为)\s*([^，。；;\n$]{2,72})"
)
# Inside `where / 其中 / 式中` clauses: `$sym \in R^{M x N}$ is ...` or `$sym$ = ...`
_WHERE_CLAUSE_TRIGGER_RE = re.compile(r"(?:\bwhere\b|\bhere\b|其中|式中)", flags=re.I)


def _infer_metric_direction(metric_label: str, explicit_dir: str = "") -> str:
    d = str(explicit_dir or "").strip().lower()
    if d in {"↑", "higher is better", "higher"}:
        return "higher"
    if d in {"↓", "lower is better", "lower"}:
        return "lower"
    text = str(metric_label or "").strip()
    if "↑" in text:
        return "higher"
    if "↓" in text:
        return "lower"
    is_low = bool(_LOWER_IS_BETTER_RE.search(text))
    is_high = bool(_HIGHER_IS_BETTER_RE.search(text))
    if is_low and not is_high:
        return "lower"
    if is_high and not is_low:
        return "higher"
    return "neutral"


def _parse_cell_number(raw: str) -> tuple[float, str] | None:
    cleaned = re.sub(r"[*_`]", "", str(raw or "")).strip()
    if not cleaned or cleaned in {"-", "—", "–", "N/A", "n/a", "/"}:
        return None
    m = _LEADING_NUM_RE.match(cleaned)
    if not m:
        return None
    token = m.group(0)
    try:
        val = float(token.replace(",", ""))
    except Exception:
        return None
    suffix = "%" if cleaned[m.end() :].lstrip().startswith("%") else ""
    return val, f"{token}{suffix}"


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    formatted = f"{val:.4f}".rstrip("0").rstrip(".")
    return formatted


def _summarize_metric_entries(
    *,
    cite_idx: int,
    table_label: str,
    metric_label: str,
    direction: str,
    entries: list[tuple[str, float, str]],
) -> str:
    if len(entries) < 2:
        return ""
    # Deduplicate identical row labels keeping first occurrence
    deduped: list[tuple[str, float, str]] = []
    seen_rows: set[str] = set()
    for r_label, val, raw_s in entries:
        key = r_label.strip().lower()
        if not key or key in seen_rows:
            continue
        seen_rows.add(key)
        deduped.append((r_label.strip(), val, raw_s))
    if len(deduped) < 2:
        return ""

    n = len(deduped)
    prefix = f"- [{cite_idx}] {table_label} · {metric_label}" if table_label else f"- [{cite_idx}] {metric_label}"

    if direction == "higher":
        ranked = sorted(deduped, key=lambda x: x[1], reverse=True)
        _best_lbl, best_v, best_s = ranked[0]
        top_tied = [item for item in ranked if abs(item[1] - best_v) <= 1e-9]
        top_names = " & ".join(item[0] for item in top_tied)
        remaining = [item for item in ranked if abs(item[1] - best_v) > 1e-9]
        if not remaining:
            return f"{prefix} (↑ higher is better, n={n}): All tied 1st = {top_names} ({best_s}, Δ = 0)."
        _sec_lbl, sec_v, sec_s = remaining[0]
        sec_tied = [item for item in remaining if abs(item[1] - sec_v) <= 1e-9]
        sec_names = " & ".join(item[0] for item in sec_tied)
        _worst_lbl, worst_v, worst_s = ranked[-1]
        worst_tied = [item for item in ranked if abs(item[1] - worst_v) <= 1e-9]
        worst_names = " & ".join(item[0] for item in worst_tied)
        delta = best_v - sec_v
        pct_note = f" / +{delta / abs(sec_v) * 100.0:.2f}%" if sec_v > 0 and not best_s.endswith("%") else ""
        span = best_v - worst_v
        first_clause = f"Tied 1st = {top_names} ({best_s})" if len(top_tied) > 1 else f"1st = {top_names} ({best_s})"
        if len(top_tied) > 1:
            second_label = "next-highest (runner-up, tied)" if len(sec_tied) > 1 else "next-highest (runner-up)"
        else:
            second_label = "2nd (tied)" if len(sec_tied) > 1 else "2nd"
        return (
            f"{prefix} (↑ higher is better, n={n}): "
            f"{first_clause}, {second_label} = {sec_names} ({sec_s}, Δ = +{_fmt_num(delta)}{pct_note}), "
            f"lowest = {worst_names} ({worst_s}, total span = +{_fmt_num(span)})."
        )

    if direction == "lower":
        ranked = sorted(deduped, key=lambda x: x[1])
        _best_lbl, best_v, best_s = ranked[0]
        top_tied = [item for item in ranked if abs(item[1] - best_v) <= 1e-9]
        top_names = " & ".join(item[0] for item in top_tied)
        remaining = [item for item in ranked if abs(item[1] - best_v) > 1e-9]
        if not remaining:
            return f"{prefix} (↓ lower is better, n={n}): All tied 1st (lowest) = {top_names} ({best_s}, Δ = 0)."
        _sec_lbl, sec_v, sec_s = remaining[0]
        sec_tied = [item for item in remaining if abs(item[1] - sec_v) <= 1e-9]
        sec_names = " & ".join(item[0] for item in sec_tied)
        _worst_lbl, worst_v, worst_s = ranked[-1]
        worst_tied = [item for item in ranked if abs(item[1] - worst_v) <= 1e-9]
        worst_names = " & ".join(item[0] for item in worst_tied)
        diff = sec_v - best_v
        pct_note = f" / -{diff / abs(sec_v) * 100.0:.2f}%" if sec_v > 0 and not best_s.endswith("%") else ""
        first_clause = (
            f"Tied 1st (lowest) = {top_names} ({best_s})"
            if len(top_tied) > 1
            else f"1st (lowest) = {top_names} ({best_s})"
        )
        if len(top_tied) > 1:
            second_label = "next-lowest (runner-up, tied)" if len(sec_tied) > 1 else "next-lowest (runner-up)"
        else:
            second_label = "2nd (tied)" if len(sec_tied) > 1 else "2nd"
        return (
            f"{prefix} (↓ lower is better, n={n}): "
            f"{first_clause}, {second_label} = {sec_names} ({sec_s}, Δ = -{_fmt_num(diff)}{pct_note}), "
            f"highest = {worst_names} ({worst_s})."
        )

    ranked_desc = sorted(deduped, key=lambda x: x[1], reverse=True)
    max_lbl, max_v, max_s = ranked_desc[0]
    min_lbl, min_v, min_s = ranked_desc[-1]
    return (
        f"{prefix} (n={n}): max = {max_lbl} ({max_s}), min = {min_lbl} ({min_s}), "
        f"range Δ = {_fmt_num(max_v - min_v)}."
    )


def _extract_markdown_table_blocks(text: str) -> list[str]:
    lines = str(text or "").splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if _MD_TABLE_LINE_RE.match(ln):
            buf.append(ln)
        else:
            if len(buf) >= 3:
                blocks.append("\n".join(buf))
            buf = []
    if len(buf) >= 3:
        blocks.append("\n".join(buf))
    return blocks


def build_deterministic_table_stats_block(
    answer_hits: list[dict[str, Any]] | None,
    *,
    max_series: int = 8,
) -> str:
    """Precompute exact Python rankings, extrema, and deltas for structured or Markdown tables in retrieved hits."""
    hits = [h for h in list(answer_hits or []) if isinstance(h, dict)]
    if not hits:
        return ""

    summary_lines: list[str] = []
    seen_series_keys: set[str] = set()

    for cite_idx, hit in enumerate(hits, start=1):
        if len(summary_lines) >= max_series:
            break
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        text = str(hit.get("text") or "").strip()
        if not text:
            continue

        # 1. Structured `table_metric` chunk
        if str(meta.get("structured_kind") or "").strip() == "table_metric":
            m_chunk = _TABLE_METRIC_CHUNK_RE.match(text)
            if m_chunk:
                t_num = int(meta.get("table_number") or 0)
                t_label = f"Table {t_num}" if t_num > 0 else "Table"
                metric_lbl = str(meta.get("table_metric_label") or m_chunk.group("metric") or "").strip()
                explicit_dir = str(meta.get("table_metric_direction") or m_chunk.group("dir") or "").strip()
                direction = _infer_metric_direction(metric_lbl, explicit_dir)
                entries: list[tuple[str, float, str]] = []
                for pair in str(m_chunk.group("pairs") or "").split(";"):
                    if "=" not in pair:
                        continue
                    r_lbl, raw_v = pair.rsplit("=", 1)
                    parsed_num = _parse_cell_number(raw_v)
                    if parsed_num is not None and r_lbl.strip():
                        entries.append((r_lbl.strip(), parsed_num[0], parsed_num[1]))
                s_key = f"{meta.get('source_path','')}|{t_label}|{metric_lbl}".lower()
                if s_key not in seen_series_keys:
                    line = _summarize_metric_entries(
                        cite_idx=cite_idx,
                        table_label=t_label,
                        metric_label=metric_lbl,
                        direction=direction,
                        entries=entries,
                    )
                    if line:
                        seen_series_keys.add(s_key)
                        summary_lines.append(line)
                continue

        # 2. Raw Markdown pipe tables inside hit text or snippets
        candidate_blobs = [text]
        for list_key in ("ref_show_snippets", "source_passages"):
            for item in list(meta.get(list_key) or []):
                if "|" in str(item or ""):
                    candidate_blobs.append(str(item))
        t_num = int(meta.get("table_number") or 0)
        t_label = f"Table {t_num}" if t_num > 0 else "Table"
        for blob in candidate_blobs:
            for tbl_md in _extract_markdown_table_blocks(blob):
                headers, rows = parse_markdown_table(tbl_md)
                if len(headers) < 2 or len(rows) < 2:
                    continue
                for col_i in range(1, len(headers)):
                    if len(summary_lines) >= max_series:
                        break
                    col_name = str(headers[col_i] or "").strip()
                    if not col_name:
                        continue
                    entries = []
                    for r in rows:
                        r_lbl = str(r[0] if r else "").strip()
                        cell_v = str(r[col_i] if col_i < len(r) else "").strip()
                        parsed_num = _parse_cell_number(cell_v)
                        if r_lbl and parsed_num is not None:
                            entries.append((r_lbl, parsed_num[0], parsed_num[1]))
                    if len(entries) < 2:
                        continue
                    s_key = f"{meta.get('source_path','')}|{t_label}|{col_name}".lower()
                    if s_key in seen_series_keys:
                        continue
                    direction = _infer_metric_direction(col_name)
                    line = _summarize_metric_entries(
                        cite_idx=cite_idx,
                        table_label=t_label,
                        metric_label=col_name,
                        direction=direction,
                        entries=entries,
                    )
                    if line:
                        seen_series_keys.add(s_key)
                        summary_lines.append(line)

    if not summary_lines:
        return ""

    return (
        "DETERMINISTIC TABLE ARITHMETIC SUMMARY (PRECOMPUTED IN PYTHON):\n"
        + "\n".join(summary_lines)
        + "\nRule: Use these exact precomputed rankings and deltas when comparing tabular values; "
        "do not perform approximate mental subtraction that contradicts the precomputed figures."
    )


def _clean_symbol_key(sym: str) -> str:
    s = str(sym or "").strip().strip("$").strip()
    s = re.sub(r"\s+", " ", s)
    # Strip trailing domain declarations like `\Phi \in \mathbb{R}^{M \times N}` -> keep full symbol for display, base for key
    base = re.split(r"\s*(?:\\in|∈|=|\\sim|∼)\s*", s, maxsplit=1)[0].strip()
    return base or s


def _is_valid_math_symbol(sym: str) -> bool:
    s = _clean_symbol_key(sym)
    if not s or len(s) > 40:
        return False
    # Reject plain multi-word prose accidentally wrapped in `$...$` or pure numbers like `$10$`
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", s):
        return False
    plain_words = re.findall(r"[A-Za-z]{4,}", re.sub(r"\\[A-Za-z]+", " ", s))
    if len(plain_words) >= 2:
        return False
    return True


def _adjacent_markdown_equation_context(meta: dict[str, Any]) -> str:
    raw_path = str(meta.get("md_path") or meta.get("source_path") or "").strip()
    if not raw_path or not raw_path.lower().endswith(".md"):
        return ""
    try:
        line_start = int(meta.get("line_start") or 0)
        line_end = int(meta.get("line_end") or line_start or 0)
    except Exception:
        return ""
    if line_start <= 0:
        return ""
    p = Path(raw_path)
    if not p.is_file():
        return ""
    try:
        all_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return ""
    lo = max(0, line_start - 12)
    hi = min(len(all_lines), max(line_end, line_start) + 14)
    # Stop at section headings or `<!-- kb_page:` only for clean paragraph context
    window = [ln for ln in all_lines[lo:hi] if not ln.lstrip().startswith("#")]
    return "\n".join(window)


def _select_indexed_hits_for_symbol_legend(
    prompt: str,
    hits: list[dict[str, Any]],
) -> list[tuple[int, dict[str, Any]]]:
    if not hits:
        return []
    indexed = [(idx, h) for idx, h in enumerate(hits, start=1)]
    scores = [float(h.get("score", 0.0) or 0.0) for _, h in indexed]
    top_score = max(scores, default=0.0)
    if top_score > 0.0:
        # Drop low-score tail papers (e.g. score 1.5 vs top 56) so unrelated formulas never pollute the legend.
        filtered = [(idx, h) for idx, h in indexed if float(h.get("score", 0.0) or 0.0) >= 0.18 * top_score]
        if filtered:
            indexed = filtered

    # If the user prompt explicitly names a paper/method (via explicit_doc_match_score or distinctive identifier in stem),
    # restrict symbol extraction to the matched target paper(s).
    q = str(prompt or "").strip()
    distinctive_ids = {
        tok.lower()
        for tok in re.findall(r"(?<![A-Za-z0-9_-])[A-Za-z][A-Za-z0-9_-]{3,32}(?![A-Za-z0-9_-])", q)
        if (tok.isupper() or any(ch.isupper() for ch in tok[1:]) or any(ch.isdigit() for ch in tok))
        and tok.lower() not in {"sci", "spi", "nerf", "3dgs", "ieee", "cvpr", "iccv", "eccv", "psnr", "ssim"}
    }
    explicit_matches: list[tuple[int, dict[str, Any]]] = []
    for idx, h in indexed:
        meta = h.get("meta") if isinstance(h.get("meta"), dict) else {}
        if float(meta.get("explicit_doc_match_score") or 0.0) >= 5.0:
            explicit_matches.append((idx, h))
            continue
        src_stem = Path(str(meta.get("source_path") or "")).stem.lower()
        if src_stem and any(ident in src_stem for ident in distinctive_ids):
            explicit_matches.append((idx, h))
    return explicit_matches if explicit_matches else indexed


def extract_symbol_definitions_from_hits(
    answer_hits: list[dict[str, Any]] | None,
    *,
    max_symbols: int = 12,
    scan_adjacent_md: bool = True,
    indexed_hits: list[tuple[int, dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Extract source-backed `(symbol, meaning, cite_idx, page)` tuples from retrieved passages."""
    if indexed_hits is not None:
        pairs = [(int(idx), h) for idx, h in indexed_hits if isinstance(h, dict)]
    else:
        pairs = [(idx, h) for idx, h in enumerate(list(answer_hits or []), start=1) if isinstance(h, dict)]
    found: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _record(raw_sym: str, raw_meaning: str, cite_idx: int, page: int) -> None:
        if len(found) >= max_symbols:
            return
        sym_display = re.sub(r"\s+", " ", str(raw_sym or "").strip().strip("$")).strip()
        if not _is_valid_math_symbol(sym_display):
            return
        key = _clean_symbol_key(sym_display)
        if key in seen_keys:
            return
        meaning = re.sub(r"\s+", " ", str(raw_meaning or "")).strip(" ,.;:，。；：")
        # Trim trailing conjunctions like `, and` or ` and`
        meaning = re.sub(r"(?:,\s*)?\b(?:and|respectively)\s*$", "", meaning, flags=re.I).strip(" ,.;:")
        if len(meaning) < 3:
            return
        seen_keys.add(key)
        found.append(
            {
                "symbol": sym_display,
                "meaning": meaning[:130],
                "cite_idx": cite_idx,
                "page": page,
            }
        )

    for cite_idx, hit in pairs:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        page = int(meta.get("page_start") or meta.get("page") or 0)
        blobs: list[str] = [
            str(hit.get("text") or ""),
            str(meta.get("parent_context_passage") or ""),
        ]
        for list_key in ("ref_show_snippets", "ref_snippets", "source_passages"):
            for item in list(meta.get(list_key) or hit.get(list_key) or []):
                if "$" in str(item or ""):
                    blobs.append(str(item))
        if scan_adjacent_md:
            adj = _adjacent_markdown_equation_context(meta)
            if "$" in adj:
                blobs.append(adj)

        for blob in blobs:
            if "$" not in blob:
                continue
            for m in _EN_SYM_DEF_RE.finditer(blob):
                _record(m.group(1), m.group(2), cite_idx, page)
            for m in _ZH_SYM_DEF_RE.finditer(blob):
                _record(m.group(1), m.group(2), cite_idx, page)
            if _WHERE_CLAUSE_TRIGGER_RE.search(blob):
                for m in _EN_REV_SYM_DEF_RE.finditer(blob):
                    _record(m.group(2), m.group(1), cite_idx, page)

    return found


def build_equation_symbol_legend_block(
    prompt: str,
    answer_hits: list[dict[str, Any]] | None,
) -> str:
    """Build a source-backed equation variable legend prompt block when equation/formula questions are asked."""
    hits = [h for h in list(answer_hits or []) if isinstance(h, dict)]
    if not hits:
        return ""
    q = str(prompt or "").strip()
    has_equation_query = bool(_EQUATION_QUERY_RE.search(q))
    has_display_math_hit = any(
        "$$" in str(h.get("text") or "")
        or str(((h.get("meta") or {}) if isinstance(h.get("meta"), dict) else {}).get("structured_kind") or "") == "equation"
        for h in hits
    )
    if not has_equation_query and not has_display_math_hit:
        return ""

    selected_pairs = _select_indexed_hits_for_symbol_legend(q, hits)
    defs = extract_symbol_definitions_from_hits(hits, indexed_hits=selected_pairs)
    min_required = 1 if has_equation_query else 2
    if len(defs) < min_required:
        return ""

    lines: list[str] = []
    for item in defs:
        loc = f"[{item['cite_idx']}, p.{item['page']}]" if int(item["page"] or 0) > 0 else f"[{item['cite_idx']}]"
        lines.append(f"- `${item['symbol']}$`: {item['meaning']} {loc}")

    return (
        "SOURCE-BACKED EQUATION SYMBOL LEGEND:\n"
        + "\n".join(lines)
        + "\nRule: When explaining equations or variables, anchor each symbol's physical/mathematical meaning "
        "to this retrieved legend with its citation; if a symbol is not defined in the retrieved excerpts, state that explicitly."
    )
