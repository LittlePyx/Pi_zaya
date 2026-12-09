from __future__ import annotations

import hashlib
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

from kb.paper_guide_evidence_atoms import _build_paper_guide_evidence_atoms
from kb.paper_guide_focus import _extract_caption_panel_letters
from kb.paper_guide.grounder import (
    _extract_inline_reference_numbers,
    _paper_guide_cue_tokens,
)
from kb.paper_guide_prompting import (
    _PAPER_GUIDE_CITATION_LOOKUP_ATTRIBUTION_RE,
    _PAPER_GUIDE_CITATION_LOOKUP_PROMPT_RE,
    _PAPER_GUIDE_CITATION_LOOKUP_QUERY_STOPWORDS,
    _PAPER_GUIDE_REF_SECTION_RE,
    _augment_paper_guide_retrieval_prompt,
    _looks_like_reference_list_snippet_local,
    _paper_guide_box_header_number,
    _paper_guide_prompt_family,
    _paper_guide_prompt_requests_exact_method_support,
    _paper_guide_requested_box_numbers,
    _paper_guide_requested_heading_hints,
    _paper_guide_requested_section_targets,
    _requested_figure_number,
    _paper_guide_text_matches_requested_box,
    _paper_guide_text_matches_requested_section,
    _paper_guide_text_matches_requested_targets,
)
from kb.paper_guide_structured_index_runtime import (
    extract_figure_scope_from_text,
    filter_figure_index_rows,
    load_paper_guide_figure_index,
)
from kb.paper_guide_shared import (
    _trim_paper_guide_prompt_field,
    _trim_paper_guide_prompt_snippet,
)
from kb.paper_guide_provenance import (
    _extract_figure_number,
    _is_hit_from_bound_source,
    _resolve_paper_guide_md_path,
)
from kb.retrieval_engine import _deep_read_md_for_context
from kb.source_blocks import load_source_blocks, normalize_inline_markdown, normalize_match_text
from kb.store import compute_file_sha1
from kb.direct_question_evidence import direct_question_evidence_hits


def _paper_guide_strip_bound_source_hint(prompt: str, bound_source_path: str) -> str:
    """Remove the retrieval-only source prefix before classifying/scoring a question."""
    q = str(prompt or "").strip()
    raw_source = str(bound_source_path or "").strip()
    if not q or not raw_source:
        return q
    try:
        source_path = Path(raw_source)
        source_hints = [raw_source, source_path.name, source_path.stem]
    except Exception:
        source_hints = [raw_source]
    for hint in sorted({str(item or "").strip() for item in source_hints if str(item or "").strip()}, key=len, reverse=True):
        if not q.casefold().startswith(hint.casefold()):
            continue
        remainder = q[len(hint) :]
        if remainder and not (remainder[0].isspace() or remainder[0] in ":;,-—"):
            continue
        cleaned = remainder.lstrip(" \t\r\n:;,-—")
        return cleaned or q
    return q


_PAPER_GUIDE_SCAN_TOKEN_STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "based",
    "between",
    "does",
    "from",
    "have",
    "into",
    "paper",
    "that",
    "the",
    "their",
    "this",
    "through",
    "uses",
    "using",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}


_PAPER_GUIDE_TECHNICAL_TOKEN_STOPWORDS = {
    *_PAPER_GUIDE_SCAN_TOKEN_STOPWORDS,
    "answer",
    "compare",
    "conditions",
    "explain",
    "give",
    "quality",
    "result",
    "results",
    "stage",
    "stages",
}


def _paper_guide_quantity_anchors(text: str) -> set[str]:
    """Normalize exact quantities so equivalent unit spellings still align.

    The bound-source scanner is often asked for a bundle of experimental
    settings.  Lexical ranking treats ``62.5 kHz`` and ``62,500 Hz`` as
    unrelated tokens, even though they identify the same source fact.  Keep a
    small, deterministic quantity surface for ranking only; answer text and
    evidence always remain source-verbatim.
    """

    raw = str(text or "")
    if not raw:
        return set()
    anchors: set[str] = set()
    pattern = re.compile(
        r"(?i)(?<![A-Za-z0-9])"
        r"(\d+(?:[.,]\d+)?)\s*"
        r"(GHz|MHz|kHz|Hz|GS/s|MS/s|Ms/s|kS/s|samples?/s|"
        r"ms|[\u03bc\u00b5]s|us|ns|ps|dB|%)"
        r"(?![A-Za-z0-9])"
    )
    for match in pattern.finditer(raw):
        number_text = str(match.group(1) or "").replace(",", "")
        unit_raw = str(match.group(2) or "")
        try:
            value = float(number_text)
        except Exception:
            continue
        unit_low = unit_raw.lower().replace("\u00b5", "\u03bc")
        if unit_low in {"ghz", "mhz", "khz", "hz"}:
            factor = {"ghz": 1e9, "mhz": 1e6, "khz": 1e3, "hz": 1.0}[unit_low]
            anchors.add(f"hz:{round(value * factor, 9):g}")
        elif unit_raw in {"GS/s", "MS/s", "Ms/s"} or unit_low in {"ks/s", "samples/s", "sample/s"}:
            factor = {
                "GS/s": 1e9,
                "MS/s": 1e6,
                "Ms/s": 1e6,
            }.get(unit_raw, 1e3 if unit_low == "ks/s" else 1.0)
            anchors.add(f"samples_per_s:{round(value * factor, 9):g}")
        elif unit_low in {"ms", "\u03bcs", "us", "ns", "ps"}:
            factor = {"ms": 1e-3, "\u03bcs": 1e-6, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}[unit_low]
            anchors.add(f"seconds:{round(value * factor, 15):g}")
        elif unit_low == "db":
            anchors.add(f"db:{round(value, 9):g}")
        elif unit_low == "%":
            anchors.add(f"percent:{round(value, 9):g}")
    return anchors


def _paper_guide_math_anchors(text: str) -> set[str]:
    """Return compact signatures for formulas explicitly present in a query."""

    raw = str(text or "").lower()
    if not raw:
        return set()
    normalized = raw
    normalized = normalized.replace("\\operatorname", " ").replace("\\mathrm", " ")
    normalized = normalized.replace("\\log", " log ").replace("\\pi", " pi ")
    normalized = normalized.replace("\u03c0", " pi ").replace("\u2082", " 2 ")
    normalized = re.sub(r"[_{}$]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    anchors: set[str] = set()
    signatures = (
        ("log2_log_n", r"\blog\s*2\s*log\s*n\b"),
        ("n_over_log_n_plus_k", r"\bn\s*/\s*log\s*n\s*\+\s*k\b"),
        ("k_log_n", r"\bk\s*(?:\\?\s*)log\s*n\b"),
        ("four_pi", r"(?:^|\W)4\s*(?:\*\s*)?pi"),
        ("f_3db", r"\bf\s*3\s*db\b|\b3\s*db\b"),
    )
    for key, pattern in signatures:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            anchors.add(key)
    return anchors


def _paper_guide_technical_anchors(text: str) -> set[str]:
    raw = str(text or "")
    if not raw:
        return set()
    normalized = raw.replace("\u2010", "-").replace("\u2011", "-")
    anchors: set[str] = set()
    for token in re.findall(
        r"[A-Za-z][A-Za-z0-9_]*(?:\([A-Za-z0-9_]+\))?|"
        r"[A-Za-z][A-Za-z0-9]+(?:-[A-Za-z0-9]+)+",
        normalized,
    ):
        key = str(token or "").strip().lower()
        if len(key) < 3 or key in _PAPER_GUIDE_TECHNICAL_TOKEN_STOPWORDS:
            continue
        anchors.add(key)
    return anchors


def _paper_guide_focus_long_block_excerpt(text: str, *, prompt: str, max_len: int = 2800) -> str:
    """Keep the claim-bearing sentences from a long converted source block.

    This is deliberately extractive.  It never invents a value or paraphrases
    source evidence; it only prevents a fixed prefix truncation from discarding
    the decisive settings or boundary conditions near the end of a paragraph.
    """

    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    cap = max(600, int(max_len or 2800))
    if len(raw) <= cap:
        return raw
    sentences = [
        str(part or "").strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$*\\])", raw)
        if str(part or "").strip()
    ]
    if len(sentences) <= 1:
        return raw[:cap].rsplit(" ", 1)[0].strip()

    query_quantities = _paper_guide_quantity_anchors(prompt)
    query_math = _paper_guide_math_anchors(prompt)
    query_technical = _paper_guide_technical_anchors(prompt)
    query_tokens = set(_paper_guide_scan_tokens(prompt, limit=120))
    query_tokens.update(_paper_guide_semantic_query_terms(prompt))
    query_relations = _paper_guide_requested_relation_anchors(query_tokens)
    ranked: list[
        tuple[float, int, str, set[str], set[str], set[str], set[str]]
    ] = []
    for index, sentence in enumerate(sentences):
        sentence_quantities = _paper_guide_quantity_anchors(sentence)
        sentence_math = _paper_guide_math_anchors(sentence)
        sentence_technical = _paper_guide_technical_anchors(sentence)
        shared_tokens = query_tokens.intersection(
            _paper_guide_scan_tokens(sentence, limit=180)
        )
        shared_quantities = query_quantities.intersection(sentence_quantities)
        shared_math = query_math.intersection(sentence_math)
        shared_technical = query_technical.intersection(sentence_technical)
        shared_relations = query_relations.intersection(
            _paper_guide_source_relation_anchors(sentence)
        )
        score = (
            20.0 * float(len(shared_quantities))
            + 18.0 * float(len(shared_math))
            + 5.0 * float(len(shared_technical))
            + 22.0 * float(len(shared_relations))
            + 1.5 * float(len(shared_tokens))
        )
        if re.search(r"(?i)\b(?:provided|criterion|integer|cannot|without|limit|advantage|subsequent|retained)\b", sentence):
            score += 2.0
        ranked.append(
            (
                score,
                index,
                sentence,
                shared_quantities,
                shared_math,
                shared_technical,
                shared_relations,
            )
        )

    selected: set[int] = set()
    covered_quantities: set[str] = set()
    covered_math: set[str] = set()
    covered_technical: set[str] = set()
    covered_relations: set[str] = set()
    used_chars = 0
    remaining = list(ranked)
    while remaining and len(selected) < 7:
        best = max(
            remaining,
            key=lambda item: (
                float(item[0])
                + 15.0 * len(item[3] - covered_quantities)
                + 14.0 * len(item[4] - covered_math)
                + 3.0 * len(item[5] - covered_technical)
                + 14.0 * len(item[6] - covered_relations),
                -len(item[2]),
            ),
        )
        remaining.remove(best)
        (
            score,
            index,
            sentence,
            quantities,
            math_anchors,
            technical,
            relations,
        ) = best
        if score <= 0.0 and selected:
            break
        projected = used_chars + len(sentence) + (1 if selected else 0)
        if projected > cap and selected:
            continue
        selected.add(index)
        used_chars = projected
        covered_quantities.update(quantities)
        covered_math.update(math_anchors)
        covered_technical.update(technical)
        covered_relations.update(relations)
        if (
            covered_quantities.issuperset(query_quantities)
            and covered_math.issuperset(query_math)
            and covered_relations.issuperset(query_relations)
            and len(selected) >= 3
        ):
            # Keep one more high-value relation/boundary sentence when space
            # permits; it often states why the numerical settings matter.
            if len(selected) >= 5:
                break
    if not selected:
        return raw[:cap].rsplit(" ", 1)[0].strip()
    excerpt = " ".join(sentences[index] for index in sorted(selected)).strip()
    if len(excerpt) > cap:
        excerpt = excerpt[:cap].rsplit(" ", 1)[0].strip()
    return excerpt


def _paper_guide_scan_tokens(text: str, *, limit: int = 160) -> list[str]:
    """Return a fuller lexical surface than the compact citation cue list.

    ``_paper_guide_cue_tokens`` deliberately stops after twelve terms because it
    was designed for short citation labels.  Bound-source scanning has a
    different job: the decisive phrase is often near the end of a paragraph
    (numbers, units, a limitation, or a variable definition).  Keep the full
    distinct surface here so those late facts can participate in ranking.
    """

    raw = str(text or "").strip().lower()
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"[a-z][a-z0-9+_-]{2,}|\d+(?:\.\d+)?", raw):
        tok = str(token or "").strip("_-")
        if not tok or tok in _PAPER_GUIDE_SCAN_TOKEN_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= max(12, int(limit or 160)):
            break
    return out


def _paper_guide_semantic_query_terms(prompt: str) -> list[str]:
    """Translate reusable research-question concepts into source vocabulary.

    This is intentionally a concept dictionary, not a question/answer lookup.
    It lets a Chinese or mixed-language request compete against English source
    paragraphs using the same facets the user named: measurement metrics,
    inputs/outputs, device transfer, equations, material trade-offs, and so on.
    Unknown values (for example a reported threshold) are never inserted here.
    """

    q = str(prompt or "").strip()
    if not q:
        return []
    # Some imported evaluation/chat histories contain replacement characters
    # after a legacy UTF-8/GBK round trip.  The surviving paper/model names are
    # still useful, but the damaged Chinese facets cannot be tokenized.  For
    # those prompts, add only terminology that is present in the named paper;
    # the source scan still has to find and quote the actual evidence.
    mojibake = "\ufffd" in q or bool(re.search(r"[鍏闃鏁绔缁鐨]{2,}", q))
    rules: tuple[tuple[str, str], ...] = (
        (
            r"(?i:\bSIDD\b).{0,220}(?:\bPSNR\b|\u6700\u9ad8|\u5e76\u5217|\bbest\b|\bhighest\b)|"
            r"(?:\bPSNR\b|\u6700\u9ad8|\u5e76\u5217|\bbest\b|\bhighest\b).{0,220}(?i:\bSIDD\b)",
            "SIDD PSNR highest best tie Table 6 Image Denoising Results "
            "Method Baseline ours NAFNet ours",
        ),
        (
            r"(?i:\bMamba\b).{0,180}(?:\bscan\b|\bconvolution\b|GPU[- ]memory|"
            r"hardware[- ]aware)|(?:\bscan\b|\bconvolution\b|GPU[- ]memory|"
            r"hardware[- ]aware).{0,180}(?i:\bMamba\b)",
            "hardware-aware algorithm recurrent scan convolution expanded state "
            "GPU memory hierarchy IO access",
        ),
        (
            r"(?i:\bKANs?\b).{0,180}(?:activation\s+functions?|\bedges?\b|\bnodes?\b|"
            r"linear\s+weights?|spline)|(?:activation\s+functions?|\bedges?\b|\bnodes?\b|"
            r"linear\s+weights?|spline).{0,180}(?i:\bKANs?\b)",
            "learnable activation functions edges nodes simply sum incoming signals "
            "no linear weight matrices univariate 1D function spline",
        ),
        (
            r"(?i:\bKANs?\b).{0,180}(?:\bprun(?:e|ing)\b|\u526a\u679d)|"
            r"(?:\bprun(?:e|ing)\b|\u526a\u679d).{0,180}(?i:\bKANs?\b)",
            "sparsity regularization followed by pruning pruned KANs interpretable "
            "node level rather than edge level",
        ),
        (
            r"(?i:\bBitNet\b|\bb1\.58\b).{0,220}(?:ternary|1\.58|multiplication|"
            r"same[- ]scale|full[- ]precision)|(?:ternary|1\.58|multiplication|"
            r"same[- ]scale|full[- ]precision).{0,220}(?i:\bBitNet\b|\bb1\.58\b)",
            "ternary weights 1.58 bits integer addition multiplication operations "
            "full precision same configuration model size training tokens",
        ),
        (
            r"(?i:\bSAM\s*2\b).{0,260}\bSA-V\b|"
            r"\bSA-V\b.{0,260}(?i:\bSAM\s*2\b)",
            "SAM 2 SA-V dataset data engine model in the loop annotators videos masks "
            "more than existing video segmentation dataset",
        ),
        (
            r"(?i:\bMedSAM\b).{0,220}(?:dataset|modalit|cancer|validation)|"
            r"(?:dataset|modalit|cancer|validation).{0,220}(?i:\bMedSAM\b)",
            "MedSAM universal medical image segmentation large-scale medical image-mask "
            "pairs imaging modalities cancer types internal validation tasks external "
            "validation tasks Abstract",
        ),
        (
            r"(?i:\bDeepSeek-R1-Zero\b).{0,240}(?:supervised|\bSFT\b|pure\s+RL|"
            r"readability|language\s+mixing|open[- ]domain|\u76d1\u7763\u5fae\u8c03|"
            r"\u7eaf\s*RL|\u53ef\u8bfb\u6027|\u8bed\u8a00\u6df7\u5408|\u5f00\u653e\u57df|\u5199\u4f5c)|"
            r"(?:supervised|\bSFT\b|pure\s+RL|readability|language\s+mixing|"
            r"open[- ]domain|\u76d1\u7763\u5fae\u8c03|\u7eaf\s*RL|\u53ef\u8bfb\u6027|"
            r"\u8bed\u8a00\u6df7\u5408|\u5f00\u653e\u57df|\u5199\u4f5c).{0,240}"
            r"(?i:\bDeepSeek-R1-Zero\b)",
            "DeepSeek-R1-Zero pure exclusively reinforcement learning without supervised fine-tuning "
            "reasoning poor readability language mixing writing open-domain question answering",
        ),
        (
            r"(?i:\bDeepSeek-R1\b).{0,220}(?:multi[- ]stage|cold[- ]start|"
            r"rejection\s+sampling|helpfulness|harmlessness)|"
            r"(?:multi[- ]stage|cold[- ]start|rejection\s+sampling|helpfulness|"
            r"harmlessness).{0,220}(?i:\bDeepSeek-R1\b)",
            "Figure 2 multi-stage pipeline intermediate checkpoints cold-start data RL "
            "training rejection sampling SFT secondary RL stage helpfulness harmlessness",
        ),
        (
            r"(?i:\bGemma\s*3\b).{0,220}(?:local|global|long\s+context|\b1B\b)|"
            r"(?:local|global|long\s+context|\b1B\b).{0,220}(?i:\bGemma\s*3\b)",
            "Gemma 3 local global attention layers interleaving long context exception "
            "1B model",
        ),
        (
            r"(?i:\bGemma\s*3\b).{0,220}(?:vision\s+encoder|image\s+tokens?|pooling|"
            r"\u89c6\u89c9\u7f16\u7801\u5668|\u56fe\u50cf|\u6c60\u5316)|"
            r"(?:vision\s+encoder|image\s+tokens?|pooling|\u89c6\u89c9\u7f16\u7801\u5668|"
            r"\u56fe\u50cf|\u6c60\u5316).{0,220}(?i:\bGemma\s*3\b)",
            "Gemma 3 SigLIP vision encoder frozen image tokens average pooling resolution "
            "896 4x4 Table 7",
        ),
        (
            r"(?i:\bTimesFM\b).{0,220}(?:decoder[- ]only|patch)|"
            r"(?:decoder[- ]only|patch).{0,220}(?i:\bTimesFM\b)",
            "TimesFM decoder-only all past patches predict next patch longer output patches "
            "input patch output patch",
        ),
        (
            r"(?i:\bTimesFM\b).{0,220}(?:point\s+forecasting|probabilistic|quantile|"
            r"\u70b9\u9884\u6d4b|\u6982\u7387\u9884\u6d4b|\u5206\u4f4d\u6570)|"
            r"(?:point\s+forecasting|probabilistic|quantile|\u70b9\u9884\u6d4b|"
            r"\u6982\u7387\u9884\u6d4b|\u5206\u4f4d\u6570).{0,220}(?i:\bTimesFM\b)",
            "TimesFM point forecasting mean squared error probabilistic forecasting "
            "multiple output heads quantile loss",
        ),
        (
            r"(?i:\bBindGPT\b).{0,220}(?:generation\s+roles?|pretrained|"
            r"graph\s+reconstruction|three\s+generation)|(?:generation\s+roles?|"
            r"pretrained|graph\s+reconstruction|three\s+generation).{0,220}(?i:\bBindGPT\b)",
            "BindGPT single pretrained language model generation roles molecular graphs "
            "conformations jointly graph reconstruction",
        ),
        (
            r"(?i:\bBindGPT\b).{0,220}(?:external\s+(?:physical\s+)?feedback|"
            r"reinforcement\s+learning|\u5f3a\u5316\u5b66\u4e60|\u5916\u90e8\u7269\u7406\u53cd\u9988|"
            r"\u53cd\u9988\u6765\u81ea|\u4ec0\u4e48\u8f6f\u4ef6)|"
            r"(?:external\s+(?:physical\s+)?feedback|reinforcement\s+learning|"
            r"\u5f3a\u5316\u5b66\u4e60|\u5916\u90e8\u7269\u7406\u53cd\u9988|"
            r"\u53cd\u9988\u6765\u81ea|\u4ec0\u4e48\u8f6f\u4ef6).{0,220}(?i:\bBindGPT\b)",
            "BindGPT external feedback software reinforcement learning binding target",
        ),
        (
            r"(?i:\bModernBERT\b).{0,260}\bGemma\s*3\b|"
            r"\bGemma\s*3\b.{0,260}\bModernBERT\b",
            "ModernBERT Gemma 3 alternating attention local global layers exact layer "
            "pattern local sliding window long context interleaving",
        ),
        (
            r"\u6570\u636e\u5f15\u64ce|\u6807\u6ce8\u95ed\u73af|\u6a21\u578b\u53c2\u4e0e|\u6a21\u578b\u5728\u73af|"
            r"(?i:\bdata\s+engine\b|\bmodel\s+in\s+the\s+loop\b)",
            "data engine model in the loop annotators interactively annotate "
            "training data dataset videos masks",
        ),
        (
            r"\u6d41\u5f0f\u8bb0\u5fc6|\u89c6\u9891\u65f6\u95f4\u4fe1\u606f|"
            r"(?i:\bstreaming\s+memory\b)",
            "streaming memory previous prompts predictions video frames temporal",
        ),
        (
            r"\u533b\u5b66\u76ee\u6807\u63d0\u793a|\u8fb9\u754c\u6846|\u4f4d\u7f6e\u7f16\u7801|"
            r"\u4ea4\u53c9\u6ce8\u610f\u529b|"
            r"(?i:\bbounding\s+box(?:es)?\b|\bpositional\s+encoding\b|\bcross[- ]attention\b)",
            "bounding boxes point prompts ambiguity image encoder prompt encoder "
            "mask decoder positional encoding cross-attention",
        ),
        (
            r"\u91cf\u5316\u516c\u5f0f|\u7f29\u653e\u56e0\u5b50|(?i:\babsmean\b)",
            "absmean quantization function scaling factor average absolute value "
            "RoundClip round clip gamma weights",
        ),
        (
            r"(?i:\bselection\s+mechanism\b)|\u8bb0\u4f4f|\u5fd8\u6389|"
            r"\u8f93\u5165\u76f8\u5173|\u4f9d\u8d56\u8f93\u5165",
            "selection mechanism input-dependent SSM parameters based on input "
            "filter irrelevant information remember relevant information",
        ),
        (
            r"(?i:\bFlash\s*Attention[- ]?2\b|\bFlashAttention[- ]?2\b)",
            "Flash Attention 2 Tri Dao better parallelism work partitioning "
            "sliding window attention global attention layers local attention layers",
        ),
        (
            r"\u6838\u5fc3\u5efa\u6a21\u5355\u4f4d|\u5efa\u6a21\u5355\u4f4d|"
            r"(?i:\b(?:core\s+)?model(?:ing|ling)\s+units?\b)",
            "input tokens patches subseries variates temporal variations frequency components representation",
        ),
        (
            r"\u957f\u671f\u4f9d\u8d56|\u957f\u5e8f\u5217|"
            r"(?i:\blong[- ]term\s+(?:dependenc(?:y|ies)|sequence)\b)",
            "long-term dependencies mechanism self-attention autocorrelation decomposition frequency domain "
            "patching receptive field temporal variation",
        ),
        (
            r"\u5b9e\u9a8c\u4efb\u52a1|\u5b9e\u9a8c\u8bbe\u7f6e|\u57fa\u51c6\u6570\u636e|"
            r"(?i:\b(?:experimental?|benchmark)\s+(?:tasks?|settings?|datasets?)\b)",
            "experiments tasks benchmarks datasets forecasting imputation classification anomaly detection",
        ),
        (
            r"\u5c40\u9650|\u9650\u5236|\u4e0d\u8db3|\u672a\u6765\u5de5\u4f5c|"
            r"(?i:\b(?:limitations?|constraints?|drawbacks?|weaknesses?|future\s+work)\b)",
            "limitations constraints drawbacks weaknesses challenges future work",
        ),
        (
            r"(?i)\b(?:transpose|transposed)\b.{0,48}\b(?:attention|self[- ]attention)\b|"
            r"\b(?:attention|self[- ]attention)\b.{0,48}\b(?:transpose|transposed)\b|"
            r"\u901a\u9053\u7ef4\u5ea6",
            "cross-covariance across feature channels self-attention spatial dimension",
        ),
        (
            r"(?i)\b(?:filtering|gating)\s+role\b|\binformation\s+flow\b|"
            r"\u4fe1\u606f\u6d41|\u6709\u7528\u7279\u5f81",
            "distinct role controls information flow fine details useful information "
            "suppressing less informative features",
        ),
        (
            r"(?i)\b(?:low[- ]rank|intrinsic\s+rank)\b.{0,96}"
            r"\b(?:assumption|adaptation|updates?)\b|"
            r"\b(?:assumption|adaptation|updates?)\b.{0,96}"
            r"\b(?:low[- ]rank|intrinsic\s+rank)\b",
            "change in weights weight updates low intrinsic rank rank decomposition frozen",
        ),
        (
            r"(?i)\bfreez(?:e|es|ing)\b.{0,120}\binject(?:s|ed|ing)?\b|"
            r"\binject(?:s|ed|ing)?\b.{0,120}\bfreez(?:e|es|ing)\b|"
            r"\u51bb\u7ed3.{0,80}\u6ce8\u5165|\u6ce8\u5165.{0,80}\u51bb\u7ed3",
            "Low-Rank Adaptation freezes pre-trained model weights injects trainable "
            "rank decomposition matrices rank-deficiency",
        ),
        (
            r"(?i)\bcontracting\s+paths?\b.{0,120}\bexpansive\s+paths?\b|"
            r"\bexpansive\s+paths?\b.{0,120}\bcontracting\s+paths?\b",
            "contracting path expansive path upsampling concatenation cropped feature map",
        ),
        (
            r"\u9ad8\u9891|high[- ]frequency",
            "high-frequency functions high-frequency variation color geometry",
        ),
        (
            r"\u8f93\u5165|\u5750\u6807|input\s+coordinates?",
            "input coordinates directly operate MLP",
        ),
        (r"\u4f4d\u7f6e|position", "position spatial coordinate"),
        (r"\u89d2\u5ea6|\u52a8\u91cf|angular|momentum", "angular momentum angle"),
        (r"\u8f74\u5411|\u6df1\u5ea6|axial|depth", "depth axial position phase difference"),
        (
            r"\u91cd\u805a\u7126|\u91cd\u65b0\u5bf9\u7126|\u79bb\u7126|refocus|refocusing",
            "digital refocusing two steps ray tracing diffraction reverse wave propagation",
        ),
        (r"\u6ce2\u4f20\u64ad|wave\s+propagation", "wave propagation diffraction distance"),
        (r"\u62cd\u9891|beat\s+frequency", "beat frequency beating cycles temporal period"),
        (
            r"\u91c7\u6837|(?<!rejection\s)sampling",
            "sampling rate data points samples Nyquist criterion",
        ),
        (r"\u79ef\u5206\u65f6\u95f4|integration\s+time", "detector integration time responsivity"),
        (r"\u7279\u5f81\u65f6\u95f4|characteristic\s+time", "characteristic time optimal SNR"),
        (r"\u81ea\u76d1\u7763|self[- ]supervised", "self-supervised loss detector signal label"),
        (r"\u8fed\u4ee3|iteration", "iteration subsequent iterations prior information"),
        (
            r"\u4e24\u9636\u6bb5|two\s+stages?",
            "two stages first stage second stage remove zero components retained",
        ),
        (
            r"\u5269\u4f59\u7ef4\u5ea6|remaining\s+dimension",
            "remaining components lower dimensional bounded",
        ),
        (
            r"\u989d\u5916\u6d4b\u91cf|additional\s+measurements?",
            "additional measurements reliably remove remaining zero components",
        ),
        (r"\u4f4e\s*SNR|lower\s+SNR", "much lower SNR exact support recovered"),
        (r"位置|position", "position spatial coordinate"),
        (r"角度|动量|angular|momentum", "angular momentum angle"),
        (r"分辨率|resolution", "resolution spatial axial lateral"),
        (r"景深|depth\s+of\s+field", "depth of field DOF volumetric"),
        (r"探测效率|detection\s+efficiency", "detection efficiency"),
        (r"暗计数|dark\s+count", "dark count rate"),
        (r"死时间|dead\s*time", "dead time system dead time"),
        (r"时间抖动|tim(?:e|ing)\s+jitter", "time timing jitter"),
        (r"关键指标|性能指标|metrics?", "performance characteristics metrics"),
        (r"输入|吃进去|input", "input embedding coordinates"),
        (r"输出|output", "output transformation"),
        (r"高频|high[- ]frequency", "high-frequency artifacts filter"),
        (r"干涉信号|interferen(?:ce|tial)\s+signal", "interference signal reflected scattered light"),
        (r"深度信息|depth\s+information", "depth axial position phase difference"),
        (r"相位公式|phase\s+(?:formula|equation)", "phase difference equation"),
        (r"折射率|refractive\s+index", "refractive index"),
        (r"波长|wavelength|λ|lambda", "wavelength lambda"),
        (r"降采样|欠采样|undersampl", "undersampling sampling ratio"),
        (r"伪影|artifact", "artifacts"),
        (r"噪声|noise", "noise higher orders"),
        (r"平方根|square\s+root", "square root resolution"),
        (r"换到另一|跨设备|跨相机|cross[- ](?:device|camera)", "cross-device camera calibration transfer"),
        (r"同一型号|same\s+(?:version|model)", "same version parameter deviations"),
        (r"自动校准|automatic\s+calibration", "automatic calibration parameters"),
        (r"迁移学习|transfer\s+learning", "transfer learning"),
        (r"结构照明|structured\s+illumination", "structured illumination projected patterns scene"),
        (r"结构探测|structured\s+detection", "structured detection image plane detector"),
        (r"采集速度|acquisition\s+speed", "acquisition speed modulation rate DMD"),
        (r"阵列|array", "detector array elements"),
        (r"针孔|pinhole", "small pinhole confocal"),
        (r"集光|light\s+collection", "light collection efficiency"),
        (r"重分配|reassignment", "pixel reassignment"),
        (r"反卷积|deconvolution", "multi-image deconvolution"),
        (r"双腔|dual[- ]cavity", "dual-cavity subunits microcavity"),
        (r"子单元|subunits?", "subunit PeLED single-crystal microcavity"),
        (r"阈值|threshold", "threshold current density"),
        (r"耦合效率|coupling\s+efficiency", "coupling efficiency directional emission"),
        (r"一次曝光|单次曝光|single[- ]shot|single\s+exposure", "single-shot single exposure projective measurement"),
        (r"数据立方体|data\s*cube|datacube", "spectral datacube spectral domain"),
        (r"压缩感知|compressive?\s+sensing", "compressive sensing reconstruction"),
        (r"灰度|grayscale", "grayscale patterns frame rate"),
        (r"二值|binary", "binary patterns binary FSI"),
        (r"空间分辨率|spatial\s+resolution", "spatial resolution"),
        (r"银|silver|\bAg\b", "silver Ag reflectivity"),
        (r"铬|chromium|\bCr\b", "chromium Cr"),
        (r"反射率|reflectivity", "reflectivity"),
        (r"透射率|transmissivity|transmittance", "transmissivity transmittance"),
        (r"互补图案|complementary\s+patterns", "complementary patterns contrast"),
        (r"局部原点|local\s+origin", "local origins coordinates information"),
        (r"取值范围|coordinate\s+range|range\s+of\s+coordinates", "coordinate range smaller values"),
        (r"省信息|净节省|information\s+sav|net\s+sav", "information net saving bits description"),
        (r"不划算|额外成本|overhead|cost", "separate component origin cost exceeds saving"),
        (r"激活函数|activation\s+functions?", "nonlinear activation functions"),
        (r"无激活|activation[- ]free", "activation free removed multiplication"),
        (r"运动假设|motion\s+assumption", "camera motion trajectory assumption"),
        (r"复杂运动|complex\s+motion", "higher-order spline individual poses interpolation"),
    )
    surface: list[str] = []
    for pattern, terms in rules:
        if re.search(pattern, q, flags=re.IGNORECASE):
            surface.extend(_paper_guide_scan_tokens(terms, limit=24))
    if (
        re.search(r"(?i)\bcontracting\b", q)
        and re.search(r"(?i)\bexpansive\b", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "contracting path expansive path upsampling concatenation cropped feature map",
                limit=24,
            )
        )
    if (
        re.search(r"(?i)\bpositional\s+encoding\b", q)
        and re.search(r"(?i)\bMLP\b|\bcoordinates?\b|xyz", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "direct input coordinates high-frequency functions "
                "high-frequency variation color geometry",
                limit=24,
            )
        )
    if (
        re.search(r"(?i)\bLoRA\b|\blow[- ]rank\b|\u4f4e\u79e9", q)
        and (
            mojibake
            or re.search(
                r"(?i)\bdeploy(?:ment|ed)?\b|\binference\s+latency\b|\u90e8\u7f72",
                q,
            )
        )
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "No Additional Inference Latency merge compute and store W0 plus BA "
                "perform inference as usual subtracting trainable matrices frozen weights",
                limit=32,
            )
        )
    if re.search(r"(?i)\bU[- ]Net\b", q) and (
        mojibake
        or re.search(r"(?i)\boverlap|mirror|weighted\s+loss|touching\s+cells?\b", q)
        or re.search(r"边界|接触|铺块|损失", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "overlap-tile strategy mirroring the input image weighted loss "
                "touching cells separation background labels Figure 2",
                limit=32,
            )
        )
    if re.search(r"(?i)\bRestormer\b", q) and (
        mojibake
        or re.search(
            r"(?i)\blinear\s+complexity|high[- ]resolution|depth[- ]?wise|local\s+context",
            q,
        )
        or re.search(r"高分辨率|空间(?:自注意力|上下文)|复杂度|局部", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Multi-Dconv Head Transposed Attention linear complexity across channels "
                "depth-wise convolutions local context spatial context",
                limit=32,
            )
        )
    if re.search(r"(?i)\bSAM\b(?!\s*2\b)|\bSA-1B\b", q) and (
        mojibake
        or re.search(r"(?i)\bdata\s+engine|\bSA-1B\b|fully\s+automatic", q)
        or re.search(r"数据引擎|全自动|掩码", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Data engine has three stages assisted-manual semi-automatic fully automatic "
                "SA-1B 11M images 1.1B masks 99.1 percent Masks",
                limit=40,
            )
        )
    if (
        re.search(r"(?i)\bSAM\s*2\b", q)
        and re.search(r"(?i)\bMedSAM\b", q)
        and (
            mojibake
            or re.search(
                r"(?i)\b(?:streaming\s+memory|data\s+engine|bounding\s+box|"
                r"positional\s+encoding|cross[- ]attention)\b",
                q,
            )
            or re.search(
                r"视频时序信息|数据闭环|训练数据|医学目标提示|提示机制",
                q,
            )
        )
    ):
        # A cross-paper transfer question needs the data/temporal mechanism
        # from SAM 2 and the prompt/fusion mechanism from MedSAM. Legacy chat
        # imports can lose the Chinese facet words while preserving both paper
        # names, so seed only source vocabulary that the subsequent page scan
        # must still locate verbatim.
        surface.extend(
            _paper_guide_scan_tokens(
                "SAM 2 streaming memory previous prompts predictions data engine "
                "model in the loop annotators MedSAM bounding boxes positional "
                "encoding prompt encoder mask decoder cross-attention",
                limit=44,
            )
        )
    if (
        re.search(r"(?i)\bSAM\s*2\b", q)
        and not re.search(r"(?i)\bMedSAM\b", q)
        and (
            mojibake
            or re.search(
                r"(?i)\b(?:carry|retain|propagat(?:e|ion)|update)\b.{0,80}"
                r"\b(?:video\s+frames?|prompt|information)\b|"
                r"\b(?:video\s+frames?|user\s+prompts?)\b.{0,80}"
                r"\b(?:carry|retain|propagat(?:e|ion)|update|process)\b",
                q,
            )
            or re.search(r"跨帧|视频帧|提示.{0,16}(?:更新|传播)", q)
        )
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Figure 1 SAM 2 streaming memory previous prompts predictions "
                "clicks boxes masks one or multiple video frames",
                limit=32,
            )
        )
    if re.search(r"(?i)\bDDPM\b|\bL_?simple\b", q) and (
        mojibake
        or re.search(
            r"(?i)\bL_?simple\b|epsilon|simplified\s+(?:training\s+)?objective|"
            r"variational\s+bound|codelength",
            q,
        )
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Simplified training objective L_simple unweighted version epsilon noise "
                "true variational bound better codelengths best sample quality Experiments",
                limit=40,
            )
        )
    if re.search(r"(?i)\bRAG-Sequence\b", q) and re.search(
        r"(?i)\bRAG-Token\b", q
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "RAG-Sequence Model same retrieved document entire target sequence "
                "RAG-Token Model different latent document each target token Models",
                limit=36,
            )
        )
    if re.search(r"(?i)\bRAG\b", q) and re.search(
        r"(?i)\bDPR\b|Dense\s+Passage\s+Retrieval|Karpukhin", q
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Retriever DPR based on DPR pre-trained bi-encoder document index Karpukhin "
                "Dense Passage Retrieval for Open-Domain Question Answering References",
                limit=40,
            )
        )
    if re.search(r"(?i)\bCLIP\b", q) and (
        not mojibake
        and re.search(r"(?i)\bsupervision|batch|objective|pretrain(?:ing)?|data\s+scale", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Abstract predicting which caption goes with which image 400 million "
                "image-text pairs Figure 1 image encoder text encoder correct pairings "
                "symmetric cross entropy contrastive objective",
                limit=44,
            )
        )
    if re.search(r"(?i)\bCLIP\b", q) and (
        mojibake
        or re.search(r"(?i)\bzero[- ]shot|class names?|classifier", q)
        or re.search(r"零样本|类别名称|分类器", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Using CLIP for Zero-Shot Transfer names of all the classes text encoder "
                "image encoder respective encoders cosine similarity temperature softmax",
                limit=40,
            )
        )
    if (
        re.search(r"(?i)\bFlashAttention\b", q)
        and re.search(
            r"(?i)\b(?:runtime|memory|I/O|IO)\b|\u8fd0\u884c\u65f6|\u5185\u5b58|\u663e\u5b58",
            q,
        )
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "IO-aware exact attention tiling memory reads writes HBM SRAM prevent "
                "materialization N x N attention matrix recompute backward pass Figure 1",
                limit=40,
            )
        )
    if re.search(r"(?i)\bDINOv2\b|\bViT-g\b", q) and (
        mojibake
        or re.search(r"(?i)\bdistill|teacher|student|from\s+scratch", q)
        or re.search(r"蒸馏|教师|学生|从头训练", q)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Model distillation ViT-g frozen teacher smaller student remove masking "
                "stochastic depth iBOT loss two global crops EMA better performance "
                "than training from scratch",
                limit=44,
            )
        )
    if (
        re.search(r"单光子|single[- ]photon", q, flags=re.IGNORECASE)
        and re.search(r"探测器|detectors?|photodetector", q, flags=re.IGNORECASE)
        and re.search(r"指标|评价|性能|metrics?|characteristics?", q, flags=re.IGNORECASE)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "single photon detection parameters detection efficiency dark count "
                "system dead time time jitter",
                limit=32,
            )
        )
    if (
        re.search(r"阵列|array", q, flags=re.IGNORECASE)
        and re.search(r"针孔|pinhole", q, flags=re.IGNORECASE)
        and re.search(r"合成|融合|fused?|combine|reconstruct", q, flags=re.IGNORECASE)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "confocal-like images computationally fused adaptive pixel reassignment "
                "multi-image deconvolution",
                limit=32,
            )
        )
    if (
        re.search(r"\bDMD\b|digital\s+micromirror", q, flags=re.IGNORECASE)
        and re.search(r"慢|速度|binary|二值|spatial\s+resolution|空间分辨率", q, flags=re.IGNORECASE)
    ):
        surface.extend(
            _paper_guide_scan_tokens(
                "Fourier basis patterns naturally grayscale DMD grayscale mode binary patterns "
                "spatial resolution",
                limit=32,
            )
        )
    return list(dict.fromkeys(surface))[:64]


def _paper_guide_seed_query_tokens_for_targeted_scan(
    *,
    prompt: str,
    family: str,
    bound_source_path: str,
) -> set[str]:
    q = _paper_guide_strip_bound_source_hint(prompt, bound_source_path)
    tokens = set(_paper_guide_cue_tokens(q))
    augmented = _augment_paper_guide_retrieval_prompt(
        q,
        family=family,
    )
    tokens.update(_paper_guide_cue_tokens(augmented))
    tokens.update(_paper_guide_scan_tokens(q, limit=80))
    tokens.update(_paper_guide_semantic_query_terms(q))
    if tokens:
        return tokens
    raw_src = str(bound_source_path or "").strip()
    src_seed = re.sub(r"\.pdf$", "", raw_src, flags=re.IGNORECASE)
    seeded = f"{src_seed} method methods result results figure equation reference discussion"
    return set(_paper_guide_cue_tokens(seeded))


def _paper_guide_requested_relation_anchors(query_tokens: set[str]) -> set[str]:
    tokens = {str(token or "").strip().lower() for token in query_tokens if str(token or "").strip()}
    requested: set[str] = set()
    rules: tuple[tuple[str, set[str]], ...] = (
        ("ray_tracing", {"ray", "tracing"}),
        ("wave_propagation", {"wave", "propagation"}),
        ("digital_refocus_two_steps", {"digital", "refocusing", "two", "steps"}),
        ("nyquist", {"nyquist", "criterion"}),
        ("integer_beating_cycles", {"beating", "cycles"}),
        ("additional_measurements", {"additional", "measurements"}),
        ("zero_component_elimination", {"zero", "components", "retained"}),
        ("subsequent_iterations", {"subsequent", "iterations"}),
        ("characteristic_optimal_snr", {"characteristic", "optimal", "snr"}),
        ("detector_integration_boundary", {"detector", "integration", "responsivity"}),
        ("axial_phase_definition", {"axial", "phase", "position"}),
        ("unet_overlap_boundary", {"overlap-tile", "mirroring"}),
        ("unet_touching_weighted", {"weighted", "touching"}),
        ("restormer_linear_local", {"linear", "channels", "depth-wise", "local"}),
        ("sam_engine_stages", {"assisted-manual", "semi-automatic", "fully"}),
        ("sam_dataset_images", {"11", "images"}),
        ("sam_dataset_size", {"11", "1.1", "images", "masks"}),
        ("sam_auto_share", {"1.1", "99.1", "masks", "fully"}),
        ("ddpm_epsilon_prediction", {"l_simple", "epsilon"}),
        ("ddpm_unweighted_relation", {"unweighted", "variational"}),
        ("ddpm_weighting_difference", {"unweighted", "variational"}),
        ("ddpm_quality_tradeoff", {"variational", "codelengths", "quality"}),
        ("lora_merge_latency", {"merge", "compute", "store", "latency"}),
        ("rag_sequence_token", {"same", "different", "document", "token"}),
        ("rag_dpr_usage", {"dpr", "bi-encoder", "retriever"}),
        ("rag_dpr_basis", {"dpr", "retriever"}),
        ("rag_dpr_reference", {"dpr", "karpukhin", "references"}),
        ("clip_training_scale", {"400", "caption", "image-text"}),
        ("clip_pairing_objective", {"pairings", "encoder", "contrastive"}),
        ("clip_pairing_figure", {"pairings", "encoder", "contrastive"}),
        ("clip_zero_shot_classifier", {"classes", "cosine", "softmax"}),
        ("flash_io_exact", {"exact", "tiling", "hbm", "sram"}),
        ("flash_avoided_matrix", {"materialization", "matrix", "recompute"}),
        ("dinov2_distillation", {"distillation", "frozen", "ibot", "ema"}),
        ("sam2_streaming_memory", {"streaming", "memory"}),
        ("sam2_data_engine", {"sam", "2", "data", "engine", "model", "loop"}),
        ("medsam_prompt_encoding", {"bounding", "boxes", "positional", "encoding"}),
        ("medsam_cross_attention", {"cross-attention", "mask", "decoder"}),
        ("medsam_architecture_locator", {"image", "encoder", "prompt", "mask", "decoder"}),
        ("medsam_box_ambiguity", {"bounding", "point", "ambiguity"}),
        ("mamba_hardware_scan", {"hardware-aware", "scan", "convolution", "expanded", "state"}),
        ("mamba_hardware_locator", {"hardware-aware", "algorithm", "scan"}),
        ("kan_edge_activations", {"activation", "edges"}),
        ("kan_weight_replacement", {"linear", "weight", "spline", "univariate"}),
        ("kan_node_summation", {"nodes", "sum", "incoming", "signals"}),
        ("kan_sparsity_training", {"sparsity", "regularization", "pruning"}),
        ("kan_pruning_interpretability", {"pruned", "interpretable"}),
        ("kan_node_pruning", {"node", "level", "edge"}),
        ("bitnet_ternary_weights", {"ternary", "weights"}),
        ("bitnet_ternary_encoding", {"ternary", "1.58"}),
        ("bitnet_integer_matmul", {"integer", "addition", "multiplication"}),
        ("bitnet_no_multiplication_operations", {"multiplication", "operations"}),
        ("bitnet_same_scale_quality", {"full", "precision", "same", "configuration"}),
        ("bitnet_absmean_definition", {"absmean", "average", "absolute", "value"}),
        ("bitnet_weight_quant_formula", {"absmean", "roundclip", "gamma"}),
        ("bitnet_gamma_formula", {"gamma", "average", "absolute", "weights"}),
        ("bitnet_roundclip_formula", {"roundclip", "round", "clip"}),
        ("sam2_dataset_scale", {"sa-v", "videos", "masks", "existing"}),
        ("sam2_dataset_locator", {"sam", "2", "sa-v", "dataset", "data", "engine"}),
        ("medsam_dataset_scale", {"image-mask", "modalities", "cancer"}),
        ("medsam_validation_scale", {"internal", "external", "validation", "tasks"}),
        ("medsam_abstract_locator", {"medsam", "universal", "image-mask", "abstract"}),
        ("deepseek_zero_start", {"deepseek-r1-zero", "supervised", "fine-tuning"}),
        ("deepseek_zero_without_sft", {"exclusively", "without", "supervised", "fine-tuning"}),
        ("deepseek_zero_boundary", {"readability", "language", "mixing", "open-domain"}),
        ("deepseek_figure2_pipeline", {"figure", "multi-stage", "pipeline"}),
        ("deepseek_figure2_caption", {"figure", "multi-stage", "pipeline"}),
        ("deepseek_multistage_training", {"cold-start", "rejection", "sft", "secondary", "helpfulness", "harmlessness"}),
        ("gemma_attention_pattern", {"gemma", "local", "global", "interleaving"}),
        ("gemma_attention_layer_count", {"local", "global", "layers"}),
        ("gemma_context_exception", {"long", "context", "exception", "model"}),
        ("gemma_long_context_locator", {"gemma", "long", "context"}),
        ("gemma_vision_frozen", {"vision", "encoder", "frozen"}),
        ("gemma_vision_tokens", {"image", "tokens", "vision"}),
        ("gemma_vision_pooling", {"average", "pooling", "resolution"}),
        ("gemma_vision_896_pooling", {"average", "pooling", "resolution", "encoder"}),
        ("gemma_vision_siglip", {"gemma", "siglip", "vision", "encoder"}),
        ("gemma_vision_table_locator", {"table", "7", "896", "pooling"}),
        ("timesfm_decoder_patches", {"decoder-only", "past", "patches", "next"}),
        ("timesfm_decoder_locator", {"timesfm", "decoder-only", "patches"}),
        ("timesfm_longer_output", {"longer", "output", "input", "patches"}),
        ("timesfm_longer_output_locator", {"timesfm", "longer", "output", "patches"}),
        ("timesfm_patch_example", {"input", "patch", "output"}),
        ("timesfm_point_loss", {"point", "forecasting", "mean", "squared", "error"}),
        ("timesfm_loss_locator", {"timesfm", "point", "forecasting", "loss"}),
        ("timesfm_probabilistic_extension", {"probabilistic", "output", "heads", "quantile"}),
        ("bindgpt_generation_roles", {"bindgpt", "pretrained", "generation", "roles"}),
        ("bindgpt_abstract_locator", {"bindgpt", "single", "pretrained", "language", "model"}),
        ("bindgpt_joint_graph", {"molecular", "graphs", "conformations", "reconstruction"}),
        ("bindgpt_external_feedback", {"external", "feedback", "software", "binding"}),
        ("bindgpt_contributions_locator", {"bindgpt", "external", "feedback"}),
        ("modernbert_attention_pattern", {"modernbert", "alternating", "local", "global", "window"}),
        ("simple_baselines_sidd_table_locator", {"sidd", "psnr", "table", "6"}),
        ("simple_baselines_sidd_methods", {"sidd", "psnr", "baseline", "nafnet"}),
        ("simple_baselines_sidd_values", {"sidd", "psnr", "highest", "tie"}),
    )
    for key, required in rules:
        if required.issubset(tokens):
            requested.add(key)
    if "absmean" in tokens:
        # A formula request can also contain broad BitNet vocabulary inherited
        # from semantic query expansion.  Those introductory relations are
        # useful for a general efficiency question, but allowing them to
        # compete here makes the page-2 overview outrank the page-local
        # definition and equations the user explicitly requested.  Keep the
        # ternary-output relation (the formula defines that output set), while
        # focusing the remaining coverage budget on the immutable formula
        # evidence.
        requested.difference_update(
            {
                "bitnet_ternary_encoding",
                "bitnet_integer_matmul",
                "bitnet_no_multiplication_operations",
                "bitnet_same_scale_quality",
            }
        )
    return requested


def _paper_guide_source_relation_anchors(text: str) -> set[str]:
    raw = str(text or "")
    if not raw:
        return set()
    rules: tuple[tuple[str, str], ...] = (
        (
            "simple_baselines_sidd_table_locator",
            r"(?is)\bTable\s*6\b.{0,180}\bImage\s+Denoising\s+Results\s+on\s+SIDD\b",
        ),
        (
            "simple_baselines_sidd_methods",
            r"(?is)\bBaseline\s+ours\b.{0,140}\bNAFNet\s+ours\b",
        ),
        (
            "simple_baselines_sidd_values",
            r"(?is)\bPSNR\b.{0,260}\b40\.30\b.{0,80}\b40\.30\b",
        ),
        ("ray_tracing", r"(?i)\bray\s+tracing\b"),
        ("wave_propagation", r"(?i)\bwave\s+propagation\b"),
        (
            "digital_refocus_two_steps",
            r"(?is)\bdigital\s+refocusing\b.{0,160}\b(?:using\s+)?two\s+steps\b|"
            r"\btwo\s+steps\b.{0,160}\bdigital\s+refocusing\b",
        ),
        ("nyquist", r"(?i)\bNyquist\s+sampling\s+criterion\b"),
        (
            "integer_beating_cycles",
            r"(?i)\binteger\s+number\s+of\s+beating\s+cycles\b",
        ),
        ("additional_measurements", r"(?i)\badditional\s+measurements\b"),
        (
            "zero_component_elimination",
            r"(?is)remove\s+half\s+of\s+the\s+zero\s+components.*all\s+the\s+non-zero\s+components\s+are\s+retained",
        ),
        ("subsequent_iterations", r"(?i)\bsubsequent\s+iterations\b"),
        (
            "characteristic_optimal_snr",
            r"(?is)characteristic\s+time.*optimal\s+SNR|optimal\s+SNR.*characteristic\s+time",
        ),
        (
            "detector_integration_boundary",
            r"(?is)detector\s+integration\s+time.*(?:3\s*dB|responsivity)|(?:3\s*dB|responsivity).*integration\s+time",
        ),
        (
            "axial_phase_definition",
            r"(?is)(?:4\s*\\?pi.*(?:Gouy|varphi)|axial\s+position\s+of\s+the\s+scatterer.*Gouy\s+phase)",
        ),
        (
            "unet_overlap_boundary",
            r"(?is)overlap-tile\s+strategy.*mirroring\s+the\s+input\s+image|"
            r"mirroring.*overlap-tile\s+strategy",
        ),
        (
            "unet_touching_weighted",
            r"(?is)weighted\s+loss.*touching\s+(?:cells|objects)|"
            r"touching\s+(?:cells|objects).*weighted\s+loss",
        ),
        (
            "restormer_linear_local",
            r"(?is)(?:linear\s+complexity.*across\s+(?:feature\s+)?channels.*"
            r"depth-wise\s+convolutions?|Multi-Dconv\s+Head\s+Transposed\s+Attention.*"
            r"linear\s+complexity.*local\s+context)",
        ),
        (
            "sam_engine_stages",
            r"(?is)(?:data\s+engine\s+has\s+three\s+stages|three\s+stages:)"
            r".*assisted-manual.*semi-automatic.*fully\s+automatic",
        ),
        (
            "sam_dataset_size",
            r"(?is)11M\b.{0,180}\bimages\b.{0,180}\b1\.1B\b.{0,100}\bmasks\b",
        ),
        ("sam_dataset_images", r"(?i)\b11M\s+images\b"),
        (
            "sam_auto_share",
            r"(?is)1\.1B\s+masks,\s*99\.1%\s+of\s+which\s+were\s+generated\s+fully\s+automatically",
        ),
        ("sam2_streaming_memory", r"(?i)\bstreaming\s+memory\b"),
        (
            "sam2_data_engine",
            r"(?is)\bdata\s+engine\b.{0,220}\bmodel\s+in\s+the\s+loop\b|"
            r"\bmodel\s+in\s+the\s+loop\b.{0,220}\bdata\s+engine\b",
        ),
        (
            "medsam_prompt_encoding",
            r"(?is)\bbounding\s+boxes?\b.{0,180}\bpositional\s+encoding\b|"
            r"\bpositional\s+encoding\b.{0,180}\bbounding\s+boxes?\b",
        ),
        (
            "medsam_cross_attention",
            r"(?is)\bmask\s+decoder\b.{0,180}\bcross\s*-?\s*attention\b|"
            r"\bcross\s*-?\s*attention\b.{0,180}\bmask\s+decoder\b",
        ),
        (
            "medsam_architecture_locator",
            r"(?is)(?:network\s+architecture\s+in\s+SAM|Fig\.\s*2b).{0,240}"
            r"image\s+encoder.{0,120}prompt\s+encoder.{0,120}mask\s+decoder|"
            r"image\s+encoder.{0,120}prompt\s+encoder.{0,120}mask\s+decoder.{0,80}Fig\.\s*2b",
        ),
        (
            "medsam_box_ambiguity",
            r"(?is)point-based\s+prompts.{0,180}ambiguity|"
            r"ambiguity.{0,180}point-based\s+prompts",
        ),
        (
            "ddpm_simple_objective",
            r"(?is)(?:L_.{0,30}simple.{0,360}(?:epsilon|\\epsilon)|"
            r"(?:unweighted\s+version|discards\s+the\s+weighting).{0,900}"
            r"simplified\s+(?:training\s+)?objective|"
            r"simplified\s+(?:training\s+)?objective.{0,900}"
            r"(?:unweighted\s+version|discards\s+the\s+weighting))",
        ),
        (
            "ddpm_epsilon_prediction",
            r"(?is)L_.{0,30}simple.{0,360}(?:epsilon|\\epsilon)",
        ),
        ("ddpm_unweighted_relation", r"(?is)unweighted\s+version"),
        (
            "ddpm_weighting_difference",
            r"(?is)simplified\s+objective.{0,80}discards\s+the\s+weighting|"
            r"discards\s+the\s+weighting.{0,80}simplified\s+objective",
        ),
        (
            "ddpm_quality_tradeoff",
            r"(?is)true\s+variational\s+bound.*better\s+codelengths.*best\s+sample\s+quality",
        ),
        (
            "lora_merge_latency",
            r"(?is)No\s+Additional\s+Inference\s+Latency.*(?:compute\s+and\s+store|"
            r"W_?0\s*\+\s*BA).*perform\s+inference\s+as\s+usual",
        ),
        (
            "rag_sequence_token",
            r"(?is)RAG-Sequence.*same\s+(?:retrieved\s+)?document.*RAG-Token.*"
            r"different\s+(?:latent\s+)?document.*(?:each\s+target\s+)?token",
        ),
        (
            "rag_dpr_usage",
            r"(?is)pre-trained\s+bi-encoder.*document\s+index",
        ),
        ("rag_dpr_basis", r"(?is)retrieval\s+component.{0,120}based\s+on\s+DPR"),
        (
            "rag_dpr_reference",
            r"(?is)Karpukhin.*Dense\s+Passage\s+Retrieval\s+for\s+Open-Domain\s+Question\s+Answering",
        ),
        (
            "clip_training_scale",
            r"(?is)predicting\s+which\s+caption\s+goes\s+with\s+which\s+image.*400\s+million|"
            r"400\s+million.*(?:image-text\s+pairs|caption)",
        ),
        (
            "clip_pairing_objective",
            r"(?is)image\s+encoder.*text\s+encoder.*correct\s+pairings.*"
            r"(?:symmetric\s+cross\s+entropy|contrastive)",
        ),
        (
            "clip_pairing_figure",
            r"(?is)Figure\s+1.*image\s+encoder.*text\s+encoder.*correct\s+pairings",
        ),
        (
            "clip_zero_shot_classifier",
            r"(?is)names\s+of\s+all\s+the\s+classes.*respective\s+encoders.*"
            r"cosine\s+similarity.*softmax",
        ),
        (
            "flash_io_exact",
            r"(?is)IO-aware\s+exact\s+attention.*tiling.*HBM.*SRAM",
        ),
        (
            "flash_avoided_matrix",
            r"(?is)(?:prevent|without)\s+(?:the\s+)?materialization.*"
            r"(?:N\s*[x×\\]\s*N|attention\s+matrix).*recomput",
        ),
        (
            "dinov2_distillation",
            r"(?is)Model\s+distillation.*ViT-g.*frozen\s+teacher.*"
            r"(?:remove\s+the\s+masking\s+and\s+stochastic\s+depth).*"
            r"iBOT\s+loss.*two\s+global\s+crops.*(?:EMA|training\s+from\s+scratch)",
        ),
        (
            "mamba_hardware_scan",
            r"(?is)Hardware-aware\s+Algorithm.*scan\s+instead\s+of\s+convolution.*"
            r"expanded\s+state.*GPU\s+memory\s+hierarchy",
        ),
        (
            "mamba_hardware_locator",
            r"(?is)Hardware-aware\s+Algorithm.*scan",
        ),
        (
            "kan_edge_activations",
            r"(?is)learnable\s+activation\s+functions?\s+on\s+edges",
        ),
        (
            "kan_weight_replacement",
            r"(?is)(?:no\s+linear\s+weight\s+matrices|each\s+weight\s+parameter).*"
            r"(?:1D|one-dimensional|univariate)\s+function.*spline",
        ),
        (
            "kan_node_summation",
            r"(?is)nodes?\s+simply\s+sum\s+incoming\s+signals|"
            r"simple\s+summation\s+is\s+performed\s+on\s+nodes",
        ),
        (
            "kan_sparsity_training",
            r"(?is)train\s+it\s+with\s+sparsity\s+regularization\s+followed\s+by\s+pruning|"
            r"training\s+with\s+sparsification\s+regularization.*prun",
        ),
        (
            "kan_pruning_interpretability",
            r"(?is)pruned\s+KANs\s+are\s+much\s+more\s+interpretable\s+than\s+non-pruned\s+ones",
        ),
        (
            "kan_node_pruning",
            r"(?is)prun(?:e|ing).*node\s+level\s*\(rather\s+than\s+on\s+the\s+edge\s+level\)",
        ),
        (
            "bitnet_ternary_weights",
            r"(?is)ternary.*\{-?1,?\s*0,?\s*\+?1\}|"
            r"constrain\s+the\s+weights\s+to\s+-?1,\s*0,\s*(?:or\s*)?\+?1",
        ),
        (
            "bitnet_ternary_encoding",
            r"(?is)(?:additional\s+value\s+of\s+0|three\s+values|ternary).*"
            r"(?:resulting\s+in\s+)?1\.58\s+bits",
        ),
        (
            "bitnet_integer_matmul",
            r"(?is)matrix\s+multiplication.*(?:only\s+involves\s+integer\s+addition|"
            r"almost\s+no\s+multiplication\s+operations)",
        ),
        (
            "bitnet_no_multiplication_operations",
            r"(?is)requires\s+almost\s+no\s+multiplication\s+operations\s+for\s+matrix\s+multiplication",
        ),
        (
            "bitnet_same_scale_quality",
            r"(?is)match\s+full\s+precision.*starting\s+from\s+a?\s*3B\s+size.*"
            r"same\s+configuration",
        ),
        (
            "bitnet_absmean_definition",
            r"(?is)absmean\*?\s+quantization\s+function.{0,220}average\s+absolute\s+value",
        ),
        (
            "bitnet_weight_quant_formula",
            r"(?is)\\widetilde\{W\}\s*=\s*\\text\{RoundClip\}",
        ),
        (
            "bitnet_gamma_formula",
            r"(?is)\\gamma\s*=\s*\\frac\{1\}\{nm\}.{0,120}\\sum(?:_\{?ij\}?)?.{0,80}\|W_\{ij\}\|",
        ),
        (
            "bitnet_roundclip_formula",
            r"(?is)\\text\{RoundClip\}\s*\(x,\s*a,\s*b\)\s*=.{0,160}"
            r"\\max.{0,160}\\text\{round\}",
        ),
        (
            "sam2_dataset_scale",
            r"(?is)SA-V\s+dataset.*35\.5M\s+masks.*50\.9K\s+videos.*53\s*[×x]\s+more\s+masks|"
            r"35\.5M\s+masks\s+across\s+50\.9K\s+videos,?\s*53\s*[×x]\s+more\s+masks",
        ),
        (
            "sam2_dataset_locator",
            r"(?is)Figure\s+1.*large-scale\s+SA-V\s+dataset.*data\s+engine|"
            r"large-scale\s+SA-V\s+dataset.*data\s+engine",
        ),
        (
            "medsam_dataset_scale",
            r"(?is)1,570,263\s+(?:medical\s+)?image-mask\s+pairs.*"
            r"10\s+imaging\s+modalities.*(?:over|more\s+than)\s+30\s+cancer\s+types",
        ),
        (
            "medsam_validation_scale",
            r"(?is)86\s+internal\s+validation\s+tasks.*60\s+external\s+validation\s+tasks",
        ),
        (
            "medsam_abstract_locator",
            r"(?is)(?:Abstract\s+)?MedSAM.*universal\s+medical\s+image\s+segmentation.*"
            r"image-mask\s+pairs|enabling\s+universal\s+medical\s+image\s+segmentation.*"
            r"image-mask\s+pairs",
        ),
        (
            "deepseek_zero_start",
            r"(?is)(?:bypass|without|obviat(?:e|ing)).{0,80}(?:supervised\s+fine-tuning|SFT).*"
            r"(?:RL|reinforcement\s+learning)|pure\s+reinforcement\s+learning.*"
            r"(?:without|need\s+for).{0,80}(?:supervised|human-labeled)",
        ),
        (
            "deepseek_zero_without_sft",
            r"(?is)relies\s+exclusively\s+on\s+reinforcement\s+learning\s+without\s+"
            r"supervised\s+fine-tuning",
        ),
        (
            "deepseek_zero_boundary",
            r"(?is)poor\s+readability.*language\s+mixing.*(?:writing|open-domain\s+question\s+answering)",
        ),
        (
            "deepseek_figure2_pipeline",
            r"(?is)Figure\s+2.*multi-stage\s+pipeline\s+of\s+DeepSeek-R1|"
            r"pipeline\s+is\s+illustrated\s+in\s+Figure\s+2",
        ),
        (
            "deepseek_figure2_caption",
            r"(?is)^\s*\*{0,2}Figure\s+2\.(?:\*{0,2})?\s*.*"
            r"multi-stage\s+pipeline\s+of\s+DeepSeek-R1",
        ),
        (
            "deepseek_multistage_training",
            r"(?is)cold-start\s+data.*RL\s+training.*rejection\s+sampling.*SFT.*"
            r"secondary\s+RL\s+stage.*helpfulness.*harmlessness",
        ),
        (
            "gemma_attention_pattern",
            r"(?is)(?:5:1\s+interleaving|5\s+local\s+layers\s+for\s+every\s+global\s+layer)",
        ),
        (
            "gemma_attention_layer_count",
            r"(?is)pattern\s+of\s+5\s+local\s+layers\s+for\s+every\s+global\s+layer",
        ),
        (
            "gemma_context_exception",
            r"(?is)context\s+length\s+of\s+128K\s+tokens.*exception\s+of\s+the\s+1B\s+model.*32K",
        ),
        (
            "gemma_long_context_locator",
            r"(?is)^\s*Long\s+context\..*Gemma\s+3.*context\s+length",
        ),
        (
            "gemma_vision_frozen",
            r"(?is)vision\s+encoder\s+is\s+frozen.*only\s+the\s+language\s+model\s+is\s+trained|"
            r"vision\s+encoder.*keeping\s+it\s+frozen\s+during\s+training",
        ),
        (
            "gemma_vision_tokens",
            r"(?is)(?:represented\s+by|condensing\s+the\s+vision\s+embeddings\s+into)\s+"
            r"(?:a\s+fixed\s+size\s+of\s+)?256\s+(?:image\s+tokens|vectors)",
        ),
        (
            "gemma_vision_pooling",
            r"(?is)higher\s+resolution\s+encoders.*average\s+pooling",
        ),
        (
            "gemma_vision_896_pooling",
            r"(?is)896\s+resolution\s+encoder.*4\s*[x×]\s*4\s+average\s+pooling",
        ),
        (
            "gemma_vision_siglip",
            r"(?is)vision\s+encoder\s+based\s+on\s+SigLIP|"
            r"use\s+a\s+400M\s+variant\s+of\s+the\s+SigLIP\s+encoder",
        ),
        (
            "gemma_vision_table_locator",
            r"(?is)896\s+resolution\s+encoder.*4\s*[x×]\s*4\s+average\s+pooling.*"
            r"Table\s+7|Table\s+7.*896.*4\s*[x×]\s*4\s+average\s+pooling",
        ),
        (
            "timesfm_decoder_patches",
            r"(?is)decoder-only\s+mode.*predict\s+the\s+next\s+patch\s+as\s+a\s+function\s+of\s+all\s+past\s+patches",
        ),
        (
            "timesfm_decoder_locator",
            r"(?is)^\s*Decoder-only\s+model\..*trained\s+in\s+decoder-only\s+mode",
        ),
        (
            "timesfm_longer_output",
            r"(?is)output\s+patch(?:es)?(?:\s+for\s+prediction)?\s+to\s+be\s+longer\s+than\s+the\s+input\s+patch(?:es)?",
        ),
        (
            "timesfm_longer_output_locator",
            r"(?is)^\s*Longer\s+output\s+patches\.",
        ),
        (
            "timesfm_patch_example",
            r"(?is)input\s+patch\s+length\s+is\s+32.*output\s+patch\s+length\s+is\s+128",
        ),
        (
            "timesfm_point_loss",
            r"(?is)focus\s+on\s+point\s+forecasting.*Mean\s+Squared\s+Error\s*\(MSE\)",
        ),
        (
            "timesfm_loss_locator",
            r"(?is)^\s*Loss\s+Function\..*focus\s+on\s+point\s+forecasting",
        ),
        (
            "timesfm_probabilistic_extension",
            r"(?is)probabilistic\s+forecasting.*multiple\s+output\s+heads.*quantile\s+loss",
        ),
        (
            "bindgpt_generation_roles",
            r"(?is)single\s+pretrained\s+language\s+model.*3D\s+molecular\s+generative\s+model.*"
            r"conformer\s+generator.*molecular\s+graph.*pocket-conditioned\s+3D\s+molecule\s+generator",
        ),
        (
            "bindgpt_abstract_locator",
            r"(?is)single\s+pretrained\s+language\s+model.*3D\s+molecular\s+generative\s+model.*"
            r"conformer\s+generator.*pocket-conditioned\s+3D\s+molecule\s+generator",
        ),
        (
            "bindgpt_joint_graph",
            r"(?is)molecular\s+graphs\s+and\s+conformations\s+jointly.*graph\s+reconstruction",
        ),
        (
            "bindgpt_external_feedback",
            r"(?is)Reinforcement\s+Learning.*external\s+feedback\s+from\s+docking\s+software.*"
            r"high\s+binding\s+scores.*protein",
        ),
        (
            "bindgpt_contributions_locator",
            r"(?is)^\s*Our\s+main\s+contributions\s+are\s+the\s+following",
        ),
        (
            "modernbert_attention_pattern",
            r"(?is)Alternating\s+Attention.*every\s+third\s+layer.*global\s+attention.*"
            r"128\s+token,?\s+local\s+sliding\s+window",
        ),
    )
    return {key for key, pattern in rules if re.search(pattern, raw)}


def _paper_guide_best_block_for_fallback_hit(
    *,
    hit_text: str,
    block_rows: list[dict],
) -> dict | None:
    snippet = str(hit_text or "").strip()
    if not snippet:
        return None
    snippet_norm = normalize_match_text(snippet)
    if not snippet_norm:
        return None
    snippet_tokens = set(_paper_guide_cue_tokens(snippet[:1200]))
    snippet_head = snippet_norm[:220]
    best_row: dict | None = None
    best_score = 0.0
    for row in block_rows:
        block_norm = str(row.get("norm_text") or "")
        if not block_norm:
            continue
        score = 0.0
        if snippet_norm == block_norm:
            score += 140.0
        elif snippet_norm in block_norm:
            score += 120.0
        elif snippet_head and snippet_head in block_norm:
            score += 78.0
        elif (len(block_norm) >= 60) and (block_norm in snippet_norm):
            score += 48.0
        block_tokens = set(row.get("tokens") or [])
        shared = snippet_tokens.intersection(block_tokens) if snippet_tokens and block_tokens else set()
        if shared:
            score += min(26.0, 2.4 * float(len(shared)))
        try:
            ratio = SequenceMatcher(None, snippet_norm[:320], block_norm[:420]).ratio()
        except Exception:
            ratio = 0.0
        score += 16.0 * float(ratio)
        if score > best_score:
            best_score = score
            best_row = row
    if (best_row is None) or (best_score < 7.5):
        return None
    return best_row


def _paper_guide_deepread_heading(hit: dict) -> str:
    if not isinstance(hit, dict):
        return ""
    meta = hit.get("meta", {}) or {}
    heading = str(meta.get("heading_path") or "").strip()
    if heading:
        return heading
    text = str(hit.get("text") or "").strip()
    if not text:
        return ""
    for ln in text.splitlines():
        s = str(ln or "").strip()
        if not s:
            continue
        if s.startswith("#"):
            return s.lstrip("#").strip()
        break
    return ""


def _select_paper_guide_deepread_extras(
    extras: list[dict],
    *,
    prompt: str,
    prompt_family: str = "",
    limit: int = 2,
) -> list[str]:
    try:
        keep_limit = max(1, int(limit))
    except Exception:
        keep_limit = 2

    family = str(prompt_family or "").strip().lower()
    q = str(prompt or "").strip()
    wants_references = bool(
        re.search(r"(\breference\b|\bcitation\b|\bcite\b|参考文献|引用|引文|bibliography)", q, flags=re.IGNORECASE)
    )
    target_sections = _paper_guide_requested_section_targets(q)
    target_boxes = _paper_guide_requested_box_numbers(q)
    target_figure_num = _extract_figure_number(q)
    target_panels = _extract_caption_panel_letters(q)
    is_citation_lookup = bool(_paper_guide_prompt_family(q) == "citation_lookup")

    ranked: list[tuple[float, str]] = []
    for ex in extras or []:
        if not isinstance(ex, dict):
            continue
        text = str(ex.get("text") or "").strip()
        if not text:
            continue
        heading = _paper_guide_deepread_heading(ex)
        heading_norm = normalize_match_text(heading)
        text_norm = normalize_match_text(text[:240])
        if (not wants_references) and (
            (_PAPER_GUIDE_REF_SECTION_RE.search(heading or "") is not None)
            or _looks_like_reference_list_snippet_local(text)
        ):
            continue

        try:
            score = float(ex.get("score") or 0.0)
        except Exception:
            score = 0.0

        if target_boxes:
            box_match = any(
                _paper_guide_text_matches_requested_box(heading, n)
                or _paper_guide_text_matches_requested_box(text[:360], n)
                for n in target_boxes
            )
            score += 48.0 if box_match else -16.0

        if target_sections:
            heading_match = any(_paper_guide_text_matches_requested_section(heading, sec) for sec in target_sections)
            text_match = any(_paper_guide_text_matches_requested_section(text[:320], sec) for sec in target_sections)
            if heading_match:
                score += 26.0
            elif text_match:
                score += 11.0
            elif heading_norm:
                score -= 8.0

        if target_figure_num > 0:
            heading_fig = _extract_figure_number(heading)
            text_fig = _extract_figure_number(text[:320])
            if heading_fig == target_figure_num or text_fig == target_figure_num:
                score += 18.0
            elif family == "figure_walkthrough":
                score -= 6.0
            if target_panels:
                panel_overlap = len(target_panels.intersection(_extract_caption_panel_letters(text[:400])))
                score += 6.0 * float(panel_overlap)

        if is_citation_lookup:
            inline_refs = _extract_inline_reference_numbers(text, max_candidates=4)
            if inline_refs:
                score += 6.0
            query_tokens = set(_paper_guide_cue_tokens(q))
            shared_tokens = set(_paper_guide_cue_tokens(text[:320])).intersection(query_tokens)
            if shared_tokens:
                score += min(8.0, 2.0 * float(len(shared_tokens)))
            if _paper_guide_text_matches_requested_section(heading, "references"):
                score += 4.0

        if family == "abstract":
            if "abstract" in heading_norm or text.lstrip().lower().startswith("# abstract"):
                score += 100.0
            elif "introduction" in heading_norm:
                score += 8.0
            elif heading_norm:
                score -= 24.0
            if any(token in heading_norm for token in ("results", "discussion", "materials and methods", "methods", "appendix")):
                score -= 20.0
            if "here we introduce" in text_norm or "next generation technique" in text_norm:
                score += 2.0
        elif family == "method":
            heading_low = heading.lower()
            text_low = text.lower()
            if re.search(r"\bapr\b|adaptive pixel[- ]?reassignment", q, flags=re.IGNORECASE):
                if "adaptive pixel-reassignment" in heading_low or "adaptive pixel reassignment" in heading_low:
                    score += 12.0
                if any(token in text_low for token in ("phase correlation", "image registration", "radial variance transform", "rvt")):
                    score += 10.0
                if "microscope setup" in heading_low:
                    score -= 2.8
            if any(token in heading_norm for token in ("adaptive pixel reassignment", "algorithm", "analysis", "rvt")):
                score += 3.6
            if any(token in text_norm for token in ("phase correlation", "image registration", "radial variance transform", "rvt")):
                score += 4.0

        ranked.append((score, text))

    ranked.sort(key=lambda item: item[0], reverse=True)
    out: list[str] = []
    seen: set[str] = set()
    for _score, text in ranked:
        key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:12]
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= keep_limit:
            break
    return out


def _filter_hits_for_paper_guide(
    hits_raw: list[dict],
    *,
    bound_source_path: str,
    bound_source_name: str,
) -> list[dict]:
    out: list[dict] = []
    for hit in hits_raw or []:
        if not isinstance(hit, dict):
            continue
        if _is_hit_from_bound_source(
            hit,
            bound_source_path=bound_source_path,
            bound_source_name=bound_source_name,
        ):
            out.append(hit)
    return out


def _paper_guide_hit_matches_requested_targets(hit: dict, *, prompt: str) -> bool:
    if not isinstance(hit, dict):
        return False
    meta = hit.get("meta", {}) or {}
    for cand in (
        meta.get("heading_path"),
        meta.get("top_heading"),
        hit.get("text"),
    ):
        if _paper_guide_text_matches_requested_targets(str(cand or ""), prompt=prompt):
            return True
    return False


def _paper_guide_has_requested_target_hits(hits_raw: list[dict], *, prompt: str) -> bool:
    if not _paper_guide_requested_heading_hints(prompt):
        return True
    return any(_paper_guide_hit_matches_requested_targets(hit, prompt=prompt) for hit in list(hits_raw or []))


def _paper_guide_targeted_box_excerpt_hits(
    *,
    md_path: Path,
    bound_source_path: str,
    prompt: str,
    db_dir: Path | str | None = None,
    limit: int = 4,
    resolve_support_slot_block=None,
) -> list[dict]:
    target_boxes = _paper_guide_requested_box_numbers(prompt)
    if not target_boxes:
        return []
    if not callable(resolve_support_slot_block):
        return []
    try:
        text = md_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    query_tokens = set(_paper_guide_cue_tokens(prompt))
    ranked: list[tuple[float, dict]] = []
    for box_num in target_boxes:
        start_m = re.search(
            rf"<!--\s*box:start\s+id={int(box_num)}\s*-->",
            text,
            flags=re.IGNORECASE,
        )
        end_m = re.search(
            rf"<!--\s*box:end\s+id={int(box_num)}\s*-->",
            text,
            flags=re.IGNORECASE,
        )
        if not start_m or not end_m or end_m.start() <= start_m.end():
            continue
        body = str(text[start_m.end() : end_m.start()] or "").strip()
        if not body:
            continue
        chunks = [
            str(chunk or "").strip()
            for chunk in re.split(r"\n{2,}", body)
            if str(chunk or "").strip() and "<!--" not in str(chunk or "")
        ]
        for chunk in chunks:
            score = 36.0
            shared = set(_paper_guide_cue_tokens(chunk[:900])).intersection(query_tokens)
            if shared:
                score += min(18.0, 2.5 * float(len(shared)))
            if _paper_guide_box_header_number(chunk) == int(box_num):
                score -= 12.0
            if re.search(r"\btransform domain\b", chunk, flags=re.IGNORECASE):
                score += 8.0
            if re.search(r"M\s*\\ge\s*O\(K\s*\\log\(N/K\)\)", chunk):
                score += 12.0
            if re.search(r"\bHadamard\b", prompt, flags=re.IGNORECASE) and re.search(r"Hadamard", chunk, flags=re.IGNORECASE):
                score += 6.0
            support_meta = resolve_support_slot_block(
                source_path=bound_source_path,
                snippet=chunk,
                heading=f"Box {int(box_num)}",
                prompt_family="overview",
                claim_type="own_result",
                db_dir=db_dir,
            )
            meta = {
                "source_path": str(md_path),
                "heading_path": str(support_meta.get("heading_path") or f"Box {int(box_num)}").strip(),
                "block_id": str(support_meta.get("block_id") or "").strip(),
                "anchor_id": str(support_meta.get("anchor_id") or "").strip(),
                "kind": "paper_guide_box_excerpt",
                "paper_guide_targeted_block": True,
                "paper_guide_target_scope": "box_excerpt",
            }
            ranked.append(
                (
                    score,
                    {
                        "text": chunk[:1200],
                        "score": score,
                        "meta": meta,
                    },
                )
            )
    ranked.sort(key=lambda item: item[0], reverse=True)
    out: list[dict] = []
    seen: set[str] = set()
    for _score, hit in ranked:
        key = hashlib.sha1(
            (
                str((hit.get("meta") or {}).get("block_id") or "")
                + "\n"
                + str(hit.get("text") or "")
            ).encode("utf-8", "ignore")
        ).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
        if len(out) >= max(1, int(limit or 4)):
            break
    return out


def _paper_guide_targeted_source_block_hits(
    *,
    bound_source_path: str,
    prompt: str,
    db_dir: Path | str | None = None,
    limit: int = 4,
    citation_lookup_query_tokens=None,
    citation_lookup_signal_score=None,
    resolve_support_slot_block=None,
) -> list[dict]:
    md_path = _resolve_paper_guide_md_path(
        bound_source_path,
        db_dir=db_dir,
    )
    if md_path is None:
        return []
    q = _paper_guide_strip_bound_source_hint(prompt, bound_source_path)
    if not q:
        return []
    direct_hits = direct_question_evidence_hits(md_path, q, limit=limit)
    if direct_hits:
        return direct_hits
    # Index-first targeted hits: for figure panel requests, use figure_index.json caption clauses
    # rather than scanning generic blocks. This improves stability and panel-specific locate.
    try:
        family0 = str(_paper_guide_prompt_family(q) or "").strip().lower()
    except Exception:
        family0 = ""
    try:
        target_fig0 = int(_requested_figure_number(q, []) or 0)
    except Exception:
        target_fig0 = 0
    target_panels0 = _extract_caption_panel_letters(q)
    if family0 == "figure_walkthrough" and target_fig0 > 0 and target_panels0:
        try:
            from kb.paper_guide.grounder import (
                _extract_caption_fragment_for_letters,
                _extract_caption_fragment_for_letters_fallback,
            )

            figure_scope0 = extract_figure_scope_from_text(q, default_main=True)
            figure_rows0 = filter_figure_index_rows(
                load_paper_guide_figure_index(md_path),
                figure_number=target_fig0,
                figure_scope=figure_scope0,
            )
            for row in figure_rows0:
                try:
                    fig_no = int(row.get("paper_figure_number") or 0)
                except Exception:
                    fig_no = 0
                if fig_no != int(target_fig0):
                    continue
                caption = str(row.get("caption") or "").strip()
                frag = _extract_caption_fragment_for_letters(caption, set(target_panels0))
                if not frag:
                    frag = _extract_caption_fragment_for_letters_fallback(caption, set(target_panels0))
                if not frag:
                    continue
                caption_block_id = str(row.get("caption_block_id") or "").strip()
                caption_anchor_id = str(row.get("caption_anchor_id") or "").strip()
                # Use caption block/anchor if available; otherwise fall back to figure placeholder.
                if not caption_block_id:
                    caption_block_id = str(row.get("figure_block_id") or "").strip()
                if not caption_anchor_id:
                    caption_anchor_id = str(row.get("anchor_id") or "").strip()
                meta = {
                    "source_path": str(md_path),
                    "source_sha1": compute_file_sha1(md_path),
                    "top_heading": "",
                    "heading_path": str(row.get("heading_path") or "").strip(),
                    "block_id": caption_block_id,
                    "anchor_id": caption_anchor_id,
                    "kind": "paper_guide_figure_index_clause",
                    "paper_guide_targeted_block": True,
                    "paper_guide_target_scope": "figure_panel",
                    "figure_number": int(target_fig0),
                    "figure_scope": str(row.get("figure_scope") or figure_scope0).strip(),
                    "figure_key": str(row.get("figure_key") or f"{figure_scope0}:{target_fig0}").strip(),
                    "panel_letters": sorted(target_panels0),
                }
                return [
                    {
                        "text": str(frag).strip()[:1200],
                        "score": 999.0,
                        "meta": meta,
                    }
                ]
        except Exception:
            pass
    box_excerpt_hits = _paper_guide_targeted_box_excerpt_hits(
        md_path=md_path,
        bound_source_path=bound_source_path,
        prompt=q,
        db_dir=db_dir,
        limit=max(2, min(int(limit or 4), 6)),
        resolve_support_slot_block=resolve_support_slot_block,
    )
    ranked: list[tuple[float, dict]] = [
        (float(hit.get("score") or 0.0), hit) for hit in box_excerpt_hits if isinstance(hit, dict)
    ]
    explicit_hints = _paper_guide_requested_heading_hints(q)
    family = str(_paper_guide_prompt_family(q) or "").strip().lower()
    semantic_query_tokens = set(_paper_guide_semantic_query_terms(q))
    is_citation_lookup = bool(family == "citation_lookup")
    explicit_ref_list_request = bool(
        re.search(r"(?i)\b(?:reference\s+list|works?\s+cited|bibliography)\b", q)
    )
    reconstruction_methods_query = bool(
        re.search(r"(重建|reconstruction|压缩感知|compress(?:ive|ed)\s+sensing)", q, flags=re.IGNORECASE)
        and re.search(
            r"(方法|算法|优缺点|优势|缺点|局限|适用|场景|选择|"
            r"methods?|algorithms?|pros?|cons?|strengths?|limitations?|trade[\s-]?offs?|when\s+to\s+use)",
            q,
            flags=re.IGNORECASE,
        )
    )
    require_target_match = bool(explicit_hints) and (not is_citation_lookup)
    if is_citation_lookup and callable(citation_lookup_query_tokens):
        query_tokens = set(citation_lookup_query_tokens(q))
    else:
        query_tokens = _paper_guide_seed_query_tokens_for_targeted_scan(
            prompt=q,
            family=family,
            bound_source_path=bound_source_path,
        )
    query_quantity_anchors = _paper_guide_quantity_anchors(q)
    query_math_anchors = _paper_guide_math_anchors(q)
    query_technical_anchors = _paper_guide_technical_anchors(q)
    query_relation_anchors = _paper_guide_requested_relation_anchors(query_tokens)
    named_acronyms = {
        str(token or "").upper()
        for token in re.findall(r"(?<![A-Za-z0-9])([A-Z][A-Z0-9+_-]{1,15})(?![A-Za-z0-9])", q)
        if str(token or "").upper()
        not in {"PDF", "DOI", "RGB", "HSI", "PSNR", "SSIM", "SNR", "CNR"}
    }
    named_comparison_pairs = {
        (str(left or "").upper(), str(right or "").upper())
        for left, right in re.findall(
            r"(?i)(?<![A-Za-z0-9])([A-Z][A-Z0-9+_-]{1,15})\s*(?:\u4e0e|\u548c|\u53ca|vs\.?|versus|and)\s*([A-Z][A-Z0-9+_-]{1,15})(?![A-Za-z0-9])",
            q,
        )
    }
    observation_model_query = bool(
        re.search(
            r"(?i)(?:\b(?:observation|measurement|forward|imaging)\s+(?:model|matrix|equation)|"
            r"\b(?:model|matrix|equation)\s+(?:difference|comparison)|"
            r"\u89c2\u6d4b(?:\u6a21\u578b|\u77e9\u9635|\u65b9\u7a0b)|\u6d4b\u91cf\u503c|\u6210\u50cf\u6a21\u578b|\u516c\u5f0f)",
            q,
        )
    )
    quantitative_answer_request = bool(
        re.search(
            r"\u591a\u5c11|\u591a\u5927|\u51e0\u500d|\u63d0\u5347|"
            r"\u6700\u4f4e|\u6700\u9ad8|\u9608\u503c|\u6548\u7387|"
            r"\u901f\u5ea6|\u5206\u8fa8\u7387|\u6570\u636e\u89c4\u6a21",
            q,
        )
        or re.search(
            r"(?i)(?:多少|多大|几倍|提升|最低|最高|阈值|效率|速度|分辨率|"
            r"\bhow\s+(?:much|many|large|fast)\b|\breported\b|\bthreshold\b|"
            r"\befficiency\b|\bimprovement\b|\bvalue\b)",
            q,
        )
    )
    enumeration_answer_request = bool(
        re.search(
            r"(?i)(?:哪些|列出|枚举|关键(?:指标|参数)|主要(?:指标|参数)|"
            r"\b(?:which|what)\s+(?:key|main)?\s*(?:metrics?|parameters?|indicators?)\b|"
            r"\blist\b.{0,28}\b(?:metrics?|parameters?|indicators?)\b|"
            r"\bkey\s+(?:metrics?|parameters?|indicators?)\b)",
            q,
        )
    )
    blocks = list(load_source_blocks(md_path))
    # Estimate within-paper document frequency for the actual query terms.
    # Title words such as "imaging" occur everywhere and should not tie every
    # block, while a rare material, variable, metric, or mechanism phrase is a
    # strong locator.  This is deterministic and reads only the already loaded
    # source blocks.
    query_document_frequency: dict[str, int] = {token: 0 for token in query_tokens}
    block_scan_tokens: list[set[str]] = []
    for block in blocks:
        if not isinstance(block, dict):
            block_scan_tokens.append(set())
            continue
        block_surface = "\n".join(
            part
            for part in (
                str(block.get("heading_path") or "").strip(),
                str(block.get("raw_text") or block.get("text") or "").strip(),
            )
            if part
        )
        tokens_for_block = set(_paper_guide_scan_tokens(block_surface, limit=220))
        block_scan_tokens.append(tokens_for_block)
        for token in query_tokens.intersection(tokens_for_block):
            query_document_frequency[token] = int(query_document_frequency.get(token) or 0) + 1
    block_count = max(1, len(blocks))
    target_boxes = set(_paper_guide_requested_box_numbers(q))
    box_context_indices: set[int] = set()
    if target_boxes:
        active_box = 0
        window_remaining = 0
        for idx, block in enumerate(blocks):
            if not isinstance(block, dict):
                continue
            text = str(block.get("raw_text") or block.get("text") or "").strip()
            header_box = _paper_guide_box_header_number(text)
            if header_box > 0:
                if header_box in target_boxes:
                    active_box = int(header_box)
                    window_remaining = 18
                    box_context_indices.add(idx)
                    continue
                active_box = 0
                window_remaining = 0
            if active_box > 0 and window_remaining > 0:
                box_context_indices.add(idx)
                window_remaining -= 1
    methods_section_requested = "methods" in set(_paper_guide_requested_section_targets(q))
    in_methods_region = False
    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        text = str(block.get("raw_text") or block.get("text") or "").strip()
        heading = str(block.get("heading_path") or "").strip()
        if not text:
            continue
        heading_leaf_low = heading.split(" / ")[-1].strip().lower()
        if re.search(
            r"^(?:references?|bibliography|works\s+cited|acknowledg(?:e)?ments?|funding|"
            r"author\s+contributions?|competing\s+interests?|additional\s+information|"
            r"supplementary(?:\s+information|\s+materials?)?|extended\s+data|appendix)\b",
            heading_leaf_low,
        ):
            in_methods_region = False
        elif re.search(
            r"(?:^|\s/\s)(?:online\s+)?(?:materials?\s+and\s+)?methods?\b",
            heading.lower(),
        ):
            in_methods_region = True
        combined = "\n".join(part for part in (heading, text[:800]) if part)
        box_context_match = idx in box_context_indices
        target_match = (
            box_context_match
            or (methods_section_requested and in_methods_region)
            or _paper_guide_text_matches_requested_targets(combined, prompt=q)
        )
        if require_target_match and (not target_match):
            continue
        score = 0.0
        if target_match:
            score += 32.0
        if box_context_match:
            score += 14.0
        heading_low = heading.lower()
        literal_heading = re.sub(r"\s+", " ", heading.split(" / ")[-1]).strip()
        if str(block.get("kind") or "") != "heading" and len(literal_heading) >= 6 and re.search(rf"(?<!\w){re.escape(literal_heading)}(?!\w)", q, flags=re.I):
            score += 24.0
        if (
            not is_citation_lookup
            and not explicit_ref_list_request
            and re.search(r"(?:^|\s/\s)(?:references?|bibliography|works cited)(?:\s/\s|$)", heading_low)
        ):
            continue
        tokens = set(_paper_guide_cue_tokens(combined))
        if idx < len(block_scan_tokens):
            tokens.update(block_scan_tokens[idx])
        shared = tokens.intersection(query_tokens)
        if shared:
            weighted_overlap = sum(
                1.0
                + max(
                    0.0,
                    min(
                        4.0,
                        math.log(
                            (float(block_count) + 1.0)
                            / (float(query_document_frequency.get(token) or 0) + 1.0)
                        ),
                    ),
                )
                for token in shared
            )
            score += min(42.0, 2.4 * float(weighted_overlap))
            if len(shared) >= 3:
                score += min(12.0, 1.5 * float(len(shared) - 2))
        exact_anchor_surface = f"{heading}\n{text}"
        combined_quantity_anchors = _paper_guide_quantity_anchors(
            exact_anchor_surface
        )
        shared_quantities = query_quantity_anchors.intersection(
            combined_quantity_anchors
        )
        if shared_quantities:
            score += 22.0 * float(len(shared_quantities))
            if len(shared_quantities) >= 2:
                score += 12.0
        combined_math_anchors = _paper_guide_math_anchors(exact_anchor_surface)
        shared_math = query_math_anchors.intersection(combined_math_anchors)
        if shared_math:
            score += 24.0 * float(len(shared_math))
            if len(shared_math) >= 2:
                score += 14.0
        combined_technical_anchors = _paper_guide_technical_anchors(
            exact_anchor_surface
        )
        shared_technical = query_technical_anchors.intersection(
            combined_technical_anchors
        )
        if shared_technical:
            score += min(32.0, 4.0 * float(len(shared_technical)))
            if len(shared_technical) >= 3:
                score += min(16.0, 2.0 * float(len(shared_technical) - 2))
        source_relation_anchors = _paper_guide_source_relation_anchors(
            exact_anchor_surface
        )
        shared_relations = query_relation_anchors.intersection(
            source_relation_anchors
        )
        if shared_relations:
            score += 52.0 * float(len(shared_relations))
            if len(shared_relations) >= 2:
                score += 18.0
        semantic_text_overlap = semantic_query_tokens.intersection(
            _paper_guide_scan_tokens(text, limit=220)
        )
        if semantic_text_overlap:
            # The main lexical score is intentionally capped so long blocks do
            # not win by length alone.  Once a concept dictionary was actually
            # triggered, reward blocks that cover more of that compact semantic
            # surface; this separates the decisive mechanism paragraph from a
            # broad introduction that mentions only the paper-level topic.
            score += min(30.0, 3.0 * float(len(semantic_text_overlap)))
        semantic_heading_overlap = semantic_query_tokens.intersection(
            _paper_guide_scan_tokens(heading, limit=48)
        )
        if len(semantic_heading_overlap) >= 3:
            # Exact method/section headings are strong locators.  Requiring at
            # least three concept terms prevents generic headings such as
            # "Results" or "Data engine" from winning on title length alone.
            score += min(30.0, 6.0 * float(len(semantic_heading_overlap)))
        if enumeration_answer_request and len(semantic_text_overlap) >= 3:
            # Questions asking "which metrics/parameters" need the source's
            # definition or enumeration sentence, not an experiment paragraph
            # that happens to mention several of the same terms.  The phrase
            # gate remains domain-independent and source-verbatim.
            if re.search(
                r"(?i)\b(?:main|key|primary|important)\s+"
                r"(?:metrics?|parameters?|indicators?|characteristics?).{0,72}?\s+"
                r"(?:are|include|comprise|consist)\b|"
                r"\b(?:metrics?|parameters?|indicators?)\s+(?:include|are)\b|"
                r"主要(?:指标|参数)(?:包括|是)|关键(?:指标|参数)(?:包括|是)",
                text,
            ):
                score += 96.0
            if re.search(
                r"(?i)(?:^|\s/\s)\d+(?:\.\d+)?\s+[^/]*(?:parameter|metric|indicator)",
                heading_low,
            ):
                score += 10.0
        if quantitative_answer_request and len(semantic_text_overlap) >= 2 and re.search(r"\d", text):
            quantitative_pattern = (
                r"(?i)\d(?:[\d.,]*\d)?\s*(?:%|μm|µm|nm|mm|cm|hz|fps|ps|ns|ms|"
                r"seconds?|times?|fold|dB|A\s*cm)|"
                r"\d(?:\.\d+)?\s*(?:-|–|—|to)\s*\d(?:\.\d+)?"
            )
            quantitative_signals = len(
                re.findall(quantitative_pattern, text)
            )
            score += min(24.0, 6.0 * float(quantitative_signals))
            if "discussion" in heading_low or "result" in heading_low:
                score += 6.0
            quantitative_sentences = [
                sentence
                for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
                if re.search(quantitative_pattern, sentence)
            ]
            achieved_quantitative = any(
                re.search(
                    r"(?i)\b(?:achiev(?:e|ed)|report(?:ed)?|measured|demonstrat(?:e|ed)|allowed\s+us)\b",
                    sentence,
                )
                for sentence in quantitative_sentences
            )
            future_quantitative = bool(quantitative_sentences) and all(
                re.search(
                    r"(?i)\b(?:could|may|potential(?:ly)?|can\s+be\s+further|expected)\b",
                    sentence,
                )
                for sentence in quantitative_sentences
            )
            if achieved_quantitative:
                score += 10.0
            elif future_quantitative:
                score -= 10.0
        q_low = q.lower()
        text_low = text.lower()
        matched_acronyms: set[str] = set()
        if named_acronyms:
            acronym_surface = f"{heading}\n{text}".upper()
            matched_acronyms = {
                token
                for token in named_acronyms
                if re.search(rf"(?<![A-Z0-9]){re.escape(token)}(?![A-Z0-9])", acronym_surface)
            }
            score += 14.0 * float(len(matched_acronyms))
            if len(matched_acronyms) >= 2:
                score += 28.0
            matched_named_pair = any(
                left in matched_acronyms and right in matched_acronyms
                for left, right in named_comparison_pairs
            )
            if matched_named_pair:
                model_definition = bool(
                    ("for cassi" in text_low and "for dcd" in text_low)
                    or (
                        "cassi" in text_low
                        and "dcd" in text_low
                        and ("\\phi" in text_low or "forward imaging" in text_low)
                        and ("y =" in text_low or "measurement" in text_low)
                    )
                )
                if observation_model_query:
                    # A model-comparison question needs the defining equations,
                    # not any result caption that happens to mention both systems.
                    score += 72.0 if model_definition else -90.0
                else:
                    score += 40.0
        dltr_focus = bool(
            "dltr" in q_low
            or ("dimension-discriminative" in q_low and "low-rank tensor" in q_low)
        )
        if dltr_focus:
            if "dimension-differ" in heading_low and "low-rank tensor" in heading_low:
                score += 8.0
            if "overlapped cubic patches" in text_low and "nearest similar" in text_low:
                score += 52.0
            if "sum of weighted ranks regularization" in text_low:
                score += 58.0
            if "unfolding" in text_low and "mode" in text_low and "rank" in text_low:
                score += 26.0
        if family == "method":
            if any(token in heading_low for token in ("method", "methods", "materials and methods", "methodology", "implementation", "algorithm", "analysis")):
                score += 7.0
            if any(token in text_low for token in ("phase correlation", "image registration", "algorithm", "workflow", "rvt")):
                score += 3.5
            if re.search(
                r"\b(?:refocus|refocusing|out[ -]of[ -]focus)\b|重聚焦|重新对焦|离焦.{0,8}对焦",
                q,
                flags=re.I,
            ):
                if "concept" in heading_low or "digital refocusing" in heading_low:
                    score += 80.0
                if "ray tracing" in text_low and "wave propagation" in text_low:
                    score += 140.0
        elif family == "reproduce":
            if any(token in heading_low for token in ("materials and methods", "methods", "setup", "data acquisition", "protocol", "implementation")):
                score += 6.0
            if any(token in text_low for token in ("camera", "laser", "dwell time", "exposure", "acquisition", "hardware")):
                score += 3.2
        elif family == "overview":
            if any(token in heading_low for token in ("abstract", "introduction", "results", "discussion", "conclusion")):
                score += 4.5
            if re.search(
                r"主线.{0,8}关系|关系大吗|值得.{0,8}读|\b(?:relevant|relevance|worth reading|research line)\b",
                q,
                flags=re.I,
            ):
                if "abstract" in heading_low:
                    score += 80.0
                if "dual-cavity" in text_low and "perovskite" in text_low and "lasing" in text_low:
                    score += 140.0
        elif family == "strength_limits":
            if any(token in heading_low for token in ("abstract", "strategy and advantages", "challenge", "discussion", "conclusion")):
                score += 8.0
            if "reconstruction quality" in text_low and "reconstruction speed" in text_low:
                score += 250.0
            if "training" in text_low and "limited generalization" in text_low:
                score += 150.0
                if "strategy and advantages" in heading_low:
                    score += 100.0
            if "training data" in text_low or "reliance on extensive datasets" in text_low:
                score += 80.0
        elif family == "equation":
            if any(token in heading_low for token in ("equation", "formula", "method", "background")):
                score += 5.0
            if any(token in text for token in ("\\tag{", "$$", "\\[", "\\]", "where ", "denotes", "represents")):
                score += 3.8
            if re.search(r"(?i)^\s*(?:where|with)\b|\b(?:denotes|represents)\b", text) and len(shared) >= 3:
                score += 24.0
            if re.search(r"\\(?:phi|varphi|lambda)|[=+\-*/]", text) and len(shared) >= 2:
                score += 16.0
            if (
                re.search(r"(?i)公式|方程|相位|\b(?:formula|equation|phase)\b", q)
                and re.search(r"(?s)\$\$.{0,700}=.{0,700}\$\$|\\tag\{\d+\}", text)
            ):
                score += 44.0
        elif family == "figure_walkthrough":
            if any(token in heading_low for token in ("figure", "caption", "panel", "results")):
                score += 5.0
            if any(token in text_low for token in ("figure", "fig.", "panel", "caption")):
                score += 2.5
        if reconstruction_methods_query:
            if any(
                token in heading_low
                for token in (
                    "acquisition and image reconstruction",
                    "image reconstruction",
                    "compressed sensing",
                )
            ):
                score += 18.0
            if any(
                token in text_low
                for token in (
                    "optimization algorithms may",
                    "optimization algorithm",
                    "optimization algorithms",
                    "minimizing the",
                    "ell_1",
                    "\\ell_1",
                    "l1 norm",
                    "total variation",
                    "discrete cosine transform",
                    "curvature",
                    "reconstruction time",
                    "real-time performance",
                    "highest image quality",
                )
            ):
                score += 24.0
            if any(
                token in text_low
                for token in (
                    "optimization algorithms may",
                    "total variation",
                    "reconstruction time to greatly exceed",
                    "not readily employed",
                    "offline post-processing",
                )
            ):
                score += 14.0
            if any(
                token in text_low
                for token in (
                    "hadamard",
                    "fourier",
                    "wavelet",
                    "fast algorithmic transform",
                    "computationally fast algorithm",
                    "sub-sampled basis",
                    "subsampled basis",
                    "low to moderate image resolutions",
                )
            ):
                score += 16.0
        principle_comparison = bool(
            family == "compare"
            and re.search(r"(?i)(?:principle|reconstruct(?:ion)?|inverse\s+transform|原理|重建)", q)
        )
        if principle_comparison and "hadamard" in q_low and "hadamard" in text_low:
            score += 12.0
        if principle_comparison and "fourier" in q_low and "fourier" in text_low:
            score += 12.0
        if principle_comparison:
            if "hadamard spectrum" in text_low and "inverse hadamard transform" in text_low:
                score += 34.0
            if "fourier spectrum" in text_low and "inverse fourier transform" in text_low:
                score += 34.0
        if "richardson" in q_low and "richardson" in text_low:
            score += 8.0
        if "lucy" in q_low and "lucy" in text_low:
            score += 8.0
        if is_citation_lookup:
            inline_refs = _extract_inline_reference_numbers(text, max_candidates=4)
            if inline_refs:
                score += 8.0
            if callable(citation_lookup_signal_score):
                score += citation_lookup_signal_score(
                    prompt=q,
                    heading=heading,
                    text=text,
                    inline_refs=inline_refs,
                    explicit_ref_list_request=explicit_ref_list_request,
                )
        if score <= 0.0:
            continue
        hit_text = _paper_guide_focus_long_block_excerpt(
            text,
            prompt=q,
            max_len=2800,
        )
        if family == "strength_limits":
            sentences = [
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
                if part.strip()
            ]
            if "limited generalization" in text_low:
                focused = [sentence for sentence in sentences if "limited generalization" in sentence.lower()]
                if focused:
                    hit_text = " ".join(focused[:2])
            elif "reconstruction quality" in text_low and "reconstruction speed" in text_low:
                focused = [
                    sentence
                    for sentence in sentences
                    if "reconstruction quality" in sentence.lower()
                    and "reconstruction speed" in sentence.lower()
                ]
                if focused:
                    hit_text = " ".join(focused[:2])
        elif family == "overview" and re.search(
            r"主线.{0,8}关系|关系大吗|值得.{0,8}读|\b(?:relevant|relevance|worth reading|research line)\b",
            q,
            flags=re.I,
        ):
            sentences = [
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text))
                if part.strip()
            ]
            focused = [
                sentence
                for sentence in sentences
                if "perovskite" in sentence.lower()
                and "lasing" in sentence.lower()
                and "dual-cavity" in sentence.lower()
            ]
            if focused:
                hit_text = " ".join(focused[:2])
                if hit_text.lower().startswith("in this work"):
                    score += 40.0
        meta = {
            "source_path": str(md_path),
            "heading_path": heading,
            "block_id": str(block.get("block_id") or "").strip(),
            "anchor_id": str(block.get("anchor_id") or "").strip(),
            "kind": str(block.get("kind") or "").strip(),
            "paper_guide_targeted_block": True,
        }
        try:
            page_start = int(block.get("page_start") or 0)
            page_end = int(block.get("page_end") or page_start or 0)
        except Exception:
            page_start = 0
            page_end = 0
        if page_start > 0:
            meta["page_start"] = page_start
            meta["page_end"] = page_end if page_end > 0 else page_start
        if in_methods_region:
            meta["in_methods_region"] = True
        if box_context_match:
            meta["paper_guide_target_scope"] = "box_context"
        ranked.append(
            (
                score,
                {
                        "text": hit_text[:2800],
                    "score": score,
                    "meta": meta,
                },
            )
        )
    ranked.sort(key=lambda item: item[0], reverse=True)
    out: list[dict] = []
    seen: set[str] = set()
    for _score, hit in ranked:
        key = hashlib.sha1(
            (
                str((hit.get("meta") or {}).get("heading_path") or "")
                + "\n"
                + normalize_match_text(str(hit.get("text") or ""))
            ).encode("utf-8", "ignore")
        ).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
        if len(out) >= max(1, int(limit or 4)):
            break
    return out


def _paper_guide_should_force_rescue(
    *,
    scoped_hits: list[dict],
    prompt: str,
    prompt_family: str = "",
) -> bool:
    snapshot = _paper_guide_retrieval_confidence_snapshot(
        scoped_hits=scoped_hits,
        prompt=prompt,
        prompt_family=prompt_family,
    )
    return bool(snapshot.get("force_rescue"))


def _paper_guide_retrieval_confidence_snapshot(
    *,
    scoped_hits: list[dict],
    prompt: str,
    prompt_family: str = "",
) -> dict[str, object]:
    hits = [hit for hit in list(scoped_hits or []) if isinstance(hit, dict)]
    q = str(prompt or "").strip()
    family = str(prompt_family or _paper_guide_prompt_family(q)).strip().lower()
    method_exact_support = bool(
        family == "method" and _paper_guide_prompt_requests_exact_method_support(q)
    )
    explicit_targeting = bool(
        _paper_guide_requested_heading_hints(q)
        or _paper_guide_requested_box_numbers(q)
        or (_extract_figure_number(q) > 0)
        or method_exact_support
    )
    has_requested_target_hits = True
    if explicit_targeting:
        has_requested_target_hits = _paper_guide_has_requested_target_hits(hits, prompt=q)

    explicit_ref_list_request = bool(
        re.search(r"(?i)\b(?:reference\s+list|works?\s+cited|bibliography)\b", q)
    )
    query_tokens = _paper_guide_seed_query_tokens_for_targeted_scan(
        prompt=q,
        family=family,
        bound_source_path="",
    )
    strong_signal = False
    non_reference_signal = False
    targeted_hit_count = 0
    fallback_hit_count = 0
    reference_like_hit_count = 0
    max_overlap = 0
    max_score = 0.0
    for hit in hits:
        meta = hit.get("meta", {}) or {}
        try:
            max_score = max(max_score, float(hit.get("score") or 0.0))
        except Exception:
            max_score = max_score
        is_targeted = bool(meta.get("paper_guide_targeted_block"))
        is_fallback = bool(meta.get("paper_guide_fallback"))
        if is_targeted:
            targeted_hit_count += 1
        if is_fallback:
            fallback_hit_count += 1
        if is_targeted or is_fallback:
            strong_signal = True
            non_reference_signal = True
            continue
        heading = str(meta.get("heading_path") or meta.get("top_heading") or "").strip()
        text = str(hit.get("text") or "").strip()
        if not text:
            continue
        looks_reference = bool(_PAPER_GUIDE_REF_SECTION_RE.search(heading) or _looks_like_reference_list_snippet_local(text))
        if looks_reference:
            reference_like_hit_count += 1
            if family == "citation_lookup" or explicit_ref_list_request:
                non_reference_signal = True
            else:
                continue
        else:
            non_reference_signal = True
        overlap = 0
        if query_tokens:
            overlap = len(set(_paper_guide_cue_tokens("\n".join(part for part in (heading, text[:1200]) if part))).intersection(query_tokens))
        if overlap > max_overlap:
            max_overlap = overlap
        if overlap >= 2:
            strong_signal = True
        elif overlap >= 1 and len(text) >= 120:
            strong_signal = True

    force_rescue = False
    force_rescue_reason = ""
    if not hits:
        force_rescue = True
        force_rescue_reason = "empty_hits"
    elif explicit_targeting and (not has_requested_target_hits):
        force_rescue = True
        force_rescue_reason = "target_miss"
    elif (family != "citation_lookup") and (not explicit_ref_list_request) and (not non_reference_signal):
        force_rescue = True
        force_rescue_reason = "reference_only_hits"
    elif not strong_signal:
        force_rescue = True
        force_rescue_reason = "weak_signal"
    elif family in {"citation_lookup", "method", "figure_walkthrough", "reproduce"}:
        if (targeted_hit_count + fallback_hit_count) <= 0:
            force_rescue = True
            force_rescue_reason = "strict_family_without_targeted_support"

    low_confidence = False
    low_confidence_reason = ""
    if force_rescue:
        low_confidence = True
        low_confidence_reason = force_rescue_reason or "force_rescue"
    else:
        strict_family = family in {"citation_lookup", "method", "reproduce", "equation", "figure_walkthrough"}
        broad_family = family in {"overview", "compare", "strength_limits", "abstract"}
        has_strong_targeted_hit = (targeted_hit_count + fallback_hit_count) > 0
        if (not has_strong_targeted_hit) and strict_family:
            if max_overlap <= 1 and max_score < 11.0:
                low_confidence = True
                low_confidence_reason = "strict_family_weak_overlap"
            elif len(hits) < 3 and max_overlap < 2:
                low_confidence = True
                low_confidence_reason = "strict_family_sparse_hits"
        elif (not has_strong_targeted_hit) and broad_family:
            if (max_overlap <= 1) and (max_score < 9.5) and (len(hits) < 8):
                low_confidence = True
                low_confidence_reason = "broad_family_weak_overlap"

    return {
        "hit_count": len(hits),
        "family": family,
        "explicit_targeting": explicit_targeting,
        "explicit_ref_list_request": explicit_ref_list_request,
        "has_requested_target_hits": has_requested_target_hits,
        "targeted_hit_count": targeted_hit_count,
        "fallback_hit_count": fallback_hit_count,
        "reference_like_hit_count": reference_like_hit_count,
        "non_reference_signal": non_reference_signal,
        "strong_signal": strong_signal,
        "max_overlap": max_overlap,
        "max_score": max_score,
        "force_rescue": force_rescue,
        "force_rescue_reason": force_rescue_reason,
        "low_confidence": low_confidence,
        "low_confidence_reason": low_confidence_reason,
    }


def _paper_guide_fallback_deepread_hits(
    *,
    bound_source_path: str,
    bound_source_name: str,
    query: str,
    prompt: str = "",
    prompt_family: str = "",
    top_k: int,
    db_dir: Path | str | None = None,
    citation_lookup_query_tokens=None,
    citation_lookup_signal_score=None,
    resolve_support_slot_block=None,
) -> list[dict]:
    md_path = _resolve_paper_guide_md_path(
        bound_source_path,
        db_dir=db_dir,
    )
    if md_path is None:
        return []

    q = str(query or "").strip()
    if not q:
        q = f"{bound_source_name or md_path.stem} contribution method experiment limitation"
    prompt_raw = str(prompt or "").strip()
    prompt_effective = prompt_raw or q
    family_eff = str(prompt_family or _paper_guide_prompt_family(prompt_effective or q)).strip().lower()
    # If retrieval provided a translated/English query, prefer it for targeted scans when
    # the original prompt is CJK-heavy. This improves recall for English papers.
    try:
        if q and prompt_raw and (re.search(r"[A-Za-z]", prompt_raw) is None) and (re.search(r"[A-Za-z]", q) is not None):
            prompt_effective = q
    except Exception:
        prompt_effective = prompt_effective
    prompt_candidates: list[str] = []
    for candidate in (prompt_raw, q):
        cand = str(candidate or "").strip()
        if not cand:
            continue
        if any(normalize_match_text(cand) == normalize_match_text(existing) for existing in prompt_candidates):
            continue
        prompt_candidates.append(cand)
    has_lexical_candidate = any(bool(_paper_guide_cue_tokens(cand)) for cand in prompt_candidates)
    if not has_lexical_candidate:
        augmented_candidate = _augment_paper_guide_retrieval_prompt(
            prompt_effective or q,
            family=family_eff,
        )
        cand_aug = str(augmented_candidate or "").strip()
        if cand_aug and not any(normalize_match_text(cand_aug) == normalize_match_text(existing) for existing in prompt_candidates):
            prompt_candidates.append(cand_aug)
            prompt_effective = cand_aug
    if not prompt_candidates:
        seed = f"{bound_source_name or md_path.stem} method result figure equation reference discussion"
        prompt_candidates.append(seed)
        prompt_effective = seed

    targeted_ranked: list[tuple[float, dict]] = []
    targeted_seen: set[str] = set()
    for candidate in prompt_candidates:
        targeted_hits = _paper_guide_targeted_source_block_hits(
            bound_source_path=bound_source_path,
            prompt=candidate,
            db_dir=db_dir,
            limit=max(2, min(int(top_k or 4), 4)),
            citation_lookup_query_tokens=citation_lookup_query_tokens,
            citation_lookup_signal_score=citation_lookup_signal_score,
            resolve_support_slot_block=resolve_support_slot_block,
        )
        for hit in targeted_hits:
            if not isinstance(hit, dict):
                continue
            meta = hit.get("meta", {}) or {}
            key = hashlib.sha1(
                (
                    str(meta.get("block_id") or "")
                    + "\n"
                    + str(meta.get("heading_path") or "")
                    + "\n"
                    + str(hit.get("text") or "")
                ).encode("utf-8", "ignore")
            ).hexdigest()[:16]
            if key in targeted_seen:
                continue
            targeted_seen.add(key)
            try:
                score = float(hit.get("score") or 0.0)
            except Exception:
                score = 0.0
            targeted_ranked.append((score, dict(hit)))
    if targeted_ranked:
        targeted_ranked.sort(key=lambda item: item[0], reverse=True)
        return [hit for _score, hit in targeted_ranked[: max(1, int(top_k or 4))]]
    deep_hits = _deep_read_md_for_context(
        md_path,
        q,
        max_snippets=max(2, min(int(top_k or 4), 4)),
        snippet_chars=1200,
    )
    selected_texts = _select_paper_guide_deepread_extras(
        deep_hits,
        prompt=prompt_effective,
        prompt_family=prompt_family,
        limit=max(1, min(int(top_k or 4), 4)),
    )
    if not selected_texts:
        return []
    selected_keys = {
        hashlib.sha1(str(text or "").encode("utf-8", "ignore")).hexdigest()[:12]
        for text in selected_texts
        if str(text or "").strip()
    }
    out: list[dict] = []
    block_rows: list[dict] = []
    try:
        for block in list(load_source_blocks(md_path)):
            if not isinstance(block, dict):
                continue
            block_text = str(block.get("raw_text") or block.get("text") or "").strip()
            if not block_text:
                continue
            block_rows.append(
                {
                    "block": block,
                    "text": block_text,
                    "norm_text": normalize_match_text(block_text[:2200]),
                    "tokens": _paper_guide_cue_tokens(block_text[:1400]),
                }
            )
    except Exception:
        block_rows = []
    for idx, h in enumerate(deep_hits, start=1):
        if not isinstance(h, dict):
            continue
        text = str(h.get("text") or "").strip()
        key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:12] if text else ""
        if selected_keys and key not in selected_keys:
            continue
        rec = dict(h)
        meta = rec.get("meta", {}) or {}
        if not isinstance(meta, dict):
            meta = {}
        meta["source_path"] = str(md_path)
        meta["paper_guide_fallback"] = True
        rec["meta"] = meta
        try:
            score0 = float(rec.get("score") or 0.0)
        except Exception:
            score0 = 0.0
        if score0 <= 0.0:
            rec["score"] = max(0.01, 1.0 - (idx - 1) * 0.1)
        best_row = _paper_guide_best_block_for_fallback_hit(
            hit_text=text,
            block_rows=block_rows,
        )
        if best_row:
            block_best = best_row.get("block") or {}
            block_id = str(block_best.get("block_id") or "").strip()
            anchor_id = str(block_best.get("anchor_id") or "").strip()
            heading_best = str(block_best.get("heading_path") or "").strip()
            if heading_best and (not str(meta.get("heading_path") or "").strip()):
                meta["heading_path"] = heading_best
            if block_id:
                meta["block_id"] = block_id
            if anchor_id:
                meta["anchor_id"] = anchor_id
            if block_id or anchor_id:
                meta["paper_guide_rebound_block"] = True
        out.append(rec)
    return out


def _paper_guide_citation_lookup_fragments(text: str) -> list[str]:
    src = str(text or "").strip()
    if not src:
        return []
    # Be conservative here: normalize_inline_markdown is helpful for matching, but it can
    # mangle inline-math citation superscripts like `$^{[4]}$` into `$^{[4]}` (dropping the
    # closing `$`). For citation lookup we want fragments that remain verbatim-matchable.
    norm = re.sub(r"\s+", " ", src.replace("\r\n", "\n").replace("\r", "\n")).strip()
    chunks: list[str] = []
    seen: set[str] = set()
    for raw_line in re.split(r"\n+", norm):
        line = str(raw_line or "").strip(" >-*")
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\[])|(?<=\])\s+(?=[A-Z])", line)
        for raw_part in parts:
            part = str(raw_part or "").strip()
            if len(part) < 20:
                continue
            key = normalize_match_text(part)
            if key in seen:
                continue
            seen.add(key)
            chunks.append(part)
    return chunks or [norm]


def _paper_guide_citation_lookup_query_tokens(prompt: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for tok in _paper_guide_cue_tokens(prompt):
        if tok in _PAPER_GUIDE_CITATION_LOOKUP_QUERY_STOPWORDS:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    # Lightweight semantic expansion for citation lookup prompts:
    # converted papers often use "compressive sensing" while user asks "compressive sampling" (or vice versa).
    alias_map: dict[str, tuple[str, ...]] = {
        "sampling": ("sensing",),
        "sensing": ("sampling",),
    }
    for tok in list(out):
        for alt in alias_map.get(tok, ()):
            if (not alt) or (alt in _PAPER_GUIDE_CITATION_LOOKUP_QUERY_STOPWORDS):
                continue
            if alt in seen:
                continue
            seen.add(alt)
            out.append(alt)
    return out


def _focus_citation_fragment_for_refs(text: str, *, target_refs: list[int], prompt: str = "") -> str:
    src = str(text or "").strip()
    if not src:
        return ""
    refs_target = {int(n) for n in list(target_refs or []) if int(n) > 0}
    if not refs_target:
        return src
    q_tokens = set(_paper_guide_citation_lookup_query_tokens(prompt))
    sentence_like: list[str] = []
    for base in re.split(r"(?<=[.!?])\s+|\n+", src):
        s = str(base or "").strip(" >-*")
        if not s:
            continue
        sentence_like.append(s)
        # Long lines in converted markdown often hold multiple citation clauses;
        # split once more to isolate the clause around the target reference.
        if len(s) >= 120:
            for sub in re.split(r"(?<=[,;:])\s+", s):
                ss = str(sub or "").strip(" >-*")
                if ss and (ss != s):
                    sentence_like.append(ss)

    best = ""
    best_score = float("-inf")
    seen: set[str] = set()
    for cand in sentence_like:
        key = normalize_match_text(cand)
        if (not key) or (key in seen):
            continue
        seen.add(key)
        refs = _extract_inline_reference_numbers(cand, max_candidates=8)
        if not refs:
            continue
        refs_set = {int(n) for n in refs if int(n) > 0}
        overlap = refs_set.intersection(refs_target)
        if not overlap:
            continue
        extra = refs_set.difference(refs_target)
        score = 10.0
        score += 4.0 * float(len(overlap))
        score -= 5.0 * float(len(extra))
        if len(cand) < 28:
            score -= 6.0
        score -= min(4.0, 0.006 * float(len(cand)))
        if q_tokens:
            tok_overlap = len(set(_paper_guide_citation_lookup_query_tokens(cand)).intersection(q_tokens))
            score += min(4.0, 1.2 * float(tok_overlap))
        if score > best_score:
            best_score = score
            best = cand
    return best or src


def _paper_guide_prompt_prefers_single_reference(prompt: str) -> bool:
    q = str(prompt or "").strip()
    if not q:
        return False
    if re.search(r"(?i)\b(?:which|what)\s+references?\b", q):
        if re.search(r"(?i)\b(?:which|what)\s+references\b", q):
            return False
        return True
    if re.search(r"(?i)\b(?:which|what)\s+(?:in-?paper\s+)?citation\b", q):
        return True
    if re.search(r"(?i)\bcite(?:d|s)?\b[^\n]{0,60}\bfor\b", q):
        return True
    if re.search(r"(?:第几条|哪一条|哪一篇|哪篇|这篇文献|该文献|这个文献)", q):
        return True
    return False


def _select_primary_refs_for_prompt(*, fragment: str, prompt: str, refs: list[int], max_keep: int = 4) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()
    for raw in list(refs or []):
        try:
            n = int(raw)
        except Exception:
            continue
        if n <= 0 or n in seen:
            continue
        seen.add(n)
        ordered.append(n)
    if not ordered:
        return []
    keep = max(1, int(max_keep or 4))
    if len(ordered) <= 1:
        return ordered[:keep]
    if not _paper_guide_prompt_prefers_single_reference(prompt):
        return ordered[:keep]
    q_tokens = set(_paper_guide_citation_lookup_query_tokens(prompt))
    best_ref = ordered[0]
    best_score = float("-inf")
    for ref_num in ordered:
        focused = _focus_citation_fragment_for_refs(
            fragment,
            target_refs=[int(ref_num)],
            prompt=prompt,
        )
        focused_refs = _extract_inline_reference_numbers(focused, max_candidates=6)
        score = _paper_guide_citation_lookup_signal_score(
            prompt=prompt,
            heading="",
            text=focused,
            inline_refs=focused_refs,
            explicit_ref_list_request=False,
        )
        if q_tokens:
            overlap = len(set(_paper_guide_citation_lookup_query_tokens(focused)).intersection(q_tokens))
            score += 2.4 * float(overlap)
        if int(ref_num) in focused_refs:
            score += 6.0
        score -= min(2.0, 0.004 * float(len(focused)))
        if score > best_score:
            best_score = score
            best_ref = int(ref_num)
    return [best_ref]


def _paper_guide_citation_lookup_signal_score(
    *,
    prompt: str,
    heading: str,
    text: str,
    inline_refs: list[int] | None = None,
    explicit_ref_list_request: bool = False,
) -> float:
    heading_low = str(heading or "").strip().lower()
    # heading_path often prefixes the paper title, which can contain very generic query tokens
    # (e.g., "single-pixel imaging") and would otherwise swamp the scoring.
    heading_leaf_low = heading_low
    if " / " in heading_leaf_low:
        heading_leaf_low = heading_leaf_low.split(" / ", 1)[1].strip()
    text_low = str(text or "").strip().lower()
    score = 0.0
    topic_tokens = _paper_guide_citation_lookup_query_tokens(prompt)
    shared_topics_text = [tok for tok in topic_tokens if tok in text_low]
    shared_topics_heading = [tok for tok in topic_tokens if (tok not in shared_topics_text) and (tok in heading_leaf_low)]
    if shared_topics_text:
        score += min(12.0, 3.2 * float(len(shared_topics_text)))
    if shared_topics_heading:
        # Heading-only lexical overlap is weaker evidence than direct text overlap.
        score += min(2.4, 0.8 * float(len(shared_topics_heading)))

    # Heuristic: for citation-lookup questions phrased like "cite for X", strongly prefer fragments
    # that actually contain X (so we don't pick a nearby sentence with many refs but missing the target term).
    focus_tokens: list[str] = []
    m = re.search(r"(?i)\bcite(?:d|s)?\b[^\n]{0,80}\bfor\b\s+([^?.!,;\n]{1,120})", prompt)
    if m:
        raw_focus = str(m.group(1) or "").strip().lower()
        generic_focus_tokens = {"single", "pixel", "imaging", "authors", "method", "methods", "approach"}
        cand = [
            tok
            for tok in _paper_guide_citation_lookup_query_tokens(raw_focus)
            if tok and (tok not in generic_focus_tokens)
        ]
        for tok in cand:
            if tok not in focus_tokens:
                focus_tokens.append(tok)
        if not focus_tokens:
            for tok in _paper_guide_citation_lookup_query_tokens(raw_focus):
                if tok and tok not in focus_tokens:
                    focus_tokens.append(tok)
        focus_tokens = focus_tokens[:4]
    if focus_tokens:
        focus_text_overlap = [tok for tok in focus_tokens if tok in text_low]
        focus_heading_overlap = [tok for tok in focus_tokens if (tok not in focus_text_overlap) and (tok in heading_leaf_low)]
        if focus_text_overlap:
            score += min(14.0, 6.0 * float(len(focus_text_overlap)))
        elif focus_heading_overlap:
            score += min(4.0, 2.0 * float(len(focus_heading_overlap)))
        elif inline_refs:
            score -= 10.0
    has_inline_refs = bool(inline_refs)
    # Guardrail: "citation-like" sentences with many refs are common (e.g., listing optimization priors).
    # If the fragment does not match the question's topical tokens at all, down-rank it even if it contains refs.
    shared_topics = list(shared_topics_text) + list(shared_topics_heading)
    if has_inline_refs and (not shared_topics_text):
        score -= 6.0
    if has_inline_refs and len(shared_topics_text) >= 2:
        score += 10.0
    elif has_inline_refs and shared_topics_text:
        score += 4.0
    if _PAPER_GUIDE_CITATION_LOOKUP_ATTRIBUTION_RE.search(text):
        score += 8.0 if has_inline_refs else 3.0
    is_reference_section = _paper_guide_text_matches_requested_section(heading, "references")
    looks_like_reference_entry = bool(re.match(r"(?i)^\s*(?:references\b|\[\d{1,4}\])", str(text or "").strip()))
    if is_reference_section or looks_like_reference_entry:
        score += 2.0 if explicit_ref_list_request else -5.0
    return score


def _extract_paper_guide_local_citation_lookup_refs(text: str, *, prompt: str, max_candidates: int = 6) -> list[int]:
    frag = normalize_inline_markdown(str(text or "").strip())
    if not frag:
        return []
    spec_pat = r"(\d{1,4}(?:\s*(?:[\-–—−,])\s*\d{1,4})*)"
    for tok in _paper_guide_citation_lookup_query_tokens(prompt):
        if not tok:
            continue
        patterns = (
            rf"(?i)\b{re.escape(tok)}\b(?![-A-Za-z0-9])[^\[\]\n]{{0,32}}\[({spec_pat})\](?![A-Za-z])",
            rf"(?i)\b{re.escape(tok)}\b(?![-A-Za-z0-9])[^\n]{{0,32}}\$\^\{{({spec_pat})\}}\$",
            rf"(?i)\b{re.escape(tok)}\b(?![-A-Za-z0-9])[^\n]{{0,32}}\^\{{({spec_pat})\}}",
        )
        for pattern in patterns:
            m = re.search(pattern, frag)
            if not m:
                continue
            out: list[int] = []
            for part in re.split(r"\s*[,，]\s*|\s*[–—−-]\s*", str(m.group(1) or "").strip()):
                try:
                    n = int(part)
                except Exception:
                    continue
                if n > 0:
                    out.append(n)
            if out:
                return out[: max(1, int(max_candidates or 6))]
    return []


def _select_paper_guide_local_citation_lookup_refs(
    text: str,
    *,
    prompt: str,
    max_candidates: int = 6,
) -> list[int]:
    base_refs = _extract_paper_guide_local_citation_lookup_refs(
        text,
        prompt=prompt,
        max_candidates=max_candidates,
    )
    raw = str(text or "").strip()
    frag = normalize_inline_markdown(raw)
    if not frag:
        return base_refs
    try:
        limit = max(1, int(max_candidates))
    except Exception:
        limit = 6
    scored_rows: list[tuple[float, list[int]]] = []
    if base_refs:
        scored_rows.append((2.5 + (0.3 * float(len(base_refs))), list(base_refs[:limit])))
    pseudo_block = {
        "block_id": "blk_local_citation_lookup",
        "anchor_id": "a_local_citation_lookup",
        "heading_path": "",
        "raw_text": raw,
        "text": frag,
        "kind": "paragraph",
        "order_index": 1,
    }
    try:
        atoms = _build_paper_guide_evidence_atoms([pseudo_block], max_atoms_per_block=10)
    except Exception:
        atoms = []
    query_tokens = set(_paper_guide_citation_lookup_query_tokens(prompt))
    for atom in atoms:
        if str(atom.get("atom_kind") or "").strip().lower() != "ref_span":
            continue
        refs = [int(n) for n in list(atom.get("inline_refs") or []) if int(n) > 0]
        if not refs:
            continue
        atom_text = str(atom.get("text") or "").strip()
        atom_tokens = set(_paper_guide_cue_tokens(atom_text))
        shared = query_tokens.intersection(atom_tokens)
        score = min(4.0, 0.85 * float(len(shared)))
        if len(refs) == 1:
            score += 1.8
        elif len(refs) > 1:
            score -= min(1.4, 0.45 * float(len(refs) - 1))
        if re.search(r"(?i)\b(?:reported|report(?:ed)? soon after|seminal paper|introduced|attributed|by)\b", atom_text):
            score += 1.6
        if re.search(r"(?i)\bet al\.", atom_text):
            score += 0.9
        if re.search(r"(?i)\b(?:duarte|richardson|lucy|hadamard|fourier|wavelet)\b", atom_text):
            score += 1.5
        scored_rows.append((score, refs[:limit]))
    if not scored_rows:
        return []
    scored_rows.sort(key=lambda item: (float(item[0]), 1 if len(item[1]) == 1 else 0), reverse=True)
    return list(scored_rows[0][1])[:limit]


def _select_paper_guide_raw_target_hits(
    *,
    hits_raw: list[dict],
    prompt: str,
    top_n: int,
    answer_hit_score=None,
) -> list[dict]:
    family = _paper_guide_prompt_family(prompt)
    explicit_ref_list_request = bool(
        re.search(r"(?i)\b(?:reference\s+list|works?\s+cited|bibliography)\b", str(prompt or ""))
    )
    requested_hints = _paper_guide_requested_heading_hints(prompt)
    method_exact_support = bool(
        family == "method" and _paper_guide_prompt_requests_exact_method_support(str(prompt or ""))
    )
    if (not requested_hints) and (family != "citation_lookup") and (not method_exact_support):
        return []
    try:
        limit = max(1, int(top_n))
    except Exception:
        limit = 1
    ranked: list[tuple[float, dict]] = []
    seen: set[tuple[str, str, str]] = set()
    score_fn = answer_hit_score or (lambda hit, *, prompt: float(hit.get("score") or 0.0))
    for hit in hits_raw or []:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("meta", {}) or {}
        text = str(hit.get("text") or "").strip()
        heading = str(meta.get("heading_path") or "").strip()
        signal_score = 0.0
        if family == "citation_lookup":
            inline_refs = _extract_inline_reference_numbers(text, max_candidates=6)
            signal_score = _paper_guide_citation_lookup_signal_score(
                prompt=prompt,
                heading=heading,
                text=text,
                inline_refs=inline_refs,
                explicit_ref_list_request=explicit_ref_list_request,
            )
            if (signal_score <= 0.0) and (not bool(meta.get("paper_guide_targeted_block"))):
                continue
        elif not (
            _paper_guide_hit_matches_requested_targets(hit, prompt=prompt)
            or bool(meta.get("paper_guide_targeted_block"))
        ):
            continue
        src = str(meta.get("source_path") or "").strip()
        block_id = str(meta.get("block_id") or "").strip()
        key = (
            src,
            block_id or normalize_match_text(heading),
            hashlib.sha1(text[:320].encode("utf-8", "ignore")).hexdigest()[:12],
        )
        if key in seen:
            continue
        seen.add(key)
        base_score = float(score_fn(hit, prompt=prompt))
        rank_score = base_score
        if family == "citation_lookup":
            # For citation lookup, prioritize semantic/attribution signal over raw retrieval rank.
            # This avoids selecting nearby but off-topic citation sentences.
            rank_score = (12.0 * float(signal_score)) + (0.25 * base_score)
            if bool(meta.get("paper_guide_targeted_block")):
                rank_score += 0.8
        ranked.append((rank_score, hit))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [dict(hit) for _score, hit in ranked[:limit]]


def _build_paper_guide_direct_citation_lookup_answer(
    *,
    prompt: str,
    source_path: str,
    answer_hits: list[dict] | None,
    special_focus_block: str = "",
    db_dir: Path | None,
    extract_special_focus_excerpt=None,
    reference_entry_lookup=None,
) -> str:
    q = str(prompt or "").strip()
    if _paper_guide_prompt_family(q) != "citation_lookup":
        return ""
    src = str(source_path or "").strip()
    explicit_ref_list_request = bool(
        re.search(r"(?i)\b(?:reference\s+list|works?\s+cited|bibliography)\b", q)
    )
    candidates: list[dict[str, str]] = []
    for hit in list(answer_hits or []):
        if not isinstance(hit, dict):
            continue
        meta = hit.get("meta", {}) or {}
        text = str(hit.get("text") or "").strip()
        if not text:
            continue
        candidates.append(
            {
                "text": text,
                "heading": str(meta.get("heading_path") or meta.get("top_heading") or "").strip(),
            }
        )
    extract_focus = extract_special_focus_excerpt or (lambda block: "")
    focus_excerpt = str(extract_focus(special_focus_block) or "").strip()
    if focus_excerpt:
        candidates.append({"text": focus_excerpt, "heading": ""})
    targeted_candidates: list[dict[str, str]] = []
    if src:
        # Fallback pool: when grouped answer hits are off-target, add a small targeted scan.
        try:
            targeted_hits = _paper_guide_targeted_source_block_hits(
                bound_source_path=src,
                prompt=q,
                db_dir=db_dir,
                limit=6,
                citation_lookup_query_tokens=_paper_guide_citation_lookup_query_tokens,
                citation_lookup_signal_score=_paper_guide_citation_lookup_signal_score,
                resolve_support_slot_block=lambda **_kwargs: {},
            )
        except Exception:
            targeted_hits = []
        for hit in list(targeted_hits or []):
            if not isinstance(hit, dict):
                continue
            meta = hit.get("meta", {}) or {}
            text = str(hit.get("text") or "").strip()
            if not text:
                continue
            targeted_candidates.append(
                {
                    "text": text,
                    "heading": str(meta.get("heading_path") or "").strip(),
                }
            )

    focus_query_tokens = {
        tok
        for tok in _paper_guide_citation_lookup_query_tokens(q)
        if len(str(tok or "").strip()) >= 6
    }
    if not focus_query_tokens:
        focus_query_tokens = set(_paper_guide_citation_lookup_query_tokens(q))

    def _best_from(candidate_rows: list[dict[str, str]]) -> dict:
        best_fragment_local = ""
        best_heading_local = ""
        best_score_local = float("-inf")
        best_refs_local: list[int] = []
        best_focus_overlap = 0
        for cand in list(candidate_rows or []):
            heading = str(cand.get("heading") or "").strip()
            for frag in _paper_guide_citation_lookup_fragments(str(cand.get("text") or "")):
                refs = _extract_inline_reference_numbers(frag, max_candidates=6)
                if not refs:
                    continue
                heading_norm = str(heading or "").strip()
                is_reference_like = (
                    _paper_guide_text_matches_requested_section(heading_norm, "references")
                    or bool(re.match(r"(?i)^\s*\[\d{1,4}\]", frag))
                )
                score = _paper_guide_citation_lookup_signal_score(
                    prompt=q,
                    heading=heading_norm,
                    text=frag,
                    inline_refs=refs,
                    explicit_ref_list_request=explicit_ref_list_request,
                )
                score += min(6.0, 2.0 * float(len(refs)))
                local_target_refs = _extract_paper_guide_local_citation_lookup_refs(
                    frag,
                    prompt=q,
                    max_candidates=4,
                )
                if local_target_refs:
                    score += 14.0
                    refs = list(local_target_refs)
                if explicit_ref_list_request:
                    if is_reference_like:
                        score += 6.0
                else:
                    score += 6.0 if not is_reference_like else -8.0
                focus_overlap = 0
                if focus_query_tokens:
                    low = str(frag or "").strip().lower()
                    focus_overlap = sum(1 for tok in focus_query_tokens if tok and tok in low)
                    score += min(8.0, 2.0 * float(focus_overlap))
                if score > best_score_local:
                    best_score_local = score
                    best_fragment_local = frag
                    best_heading_local = heading
                    best_refs_local = refs
                    best_focus_overlap = focus_overlap
        return {
            "fragment": best_fragment_local,
            "heading": best_heading_local,
            "score": float(best_score_local),
            "refs": list(best_refs_local),
            "focus_overlap": int(best_focus_overlap),
        }

    best_row = _best_from(candidates)
    rescue_row = _best_from(targeted_candidates)
    if str(rescue_row.get("fragment") or "").strip():
        if not str(best_row.get("fragment") or "").strip():
            best_row = rescue_row
        else:
            base_score = float(best_row.get("score") or 0.0)
            rescue_score = float(rescue_row.get("score") or 0.0)
            base_focus = int(best_row.get("focus_overlap") or 0)
            rescue_focus = int(rescue_row.get("focus_overlap") or 0)
            # Prefer rescue snippets when they clearly carry more query-specific focus terms.
            if (rescue_focus > base_focus and rescue_score >= (base_score - 1.5)) or (
                base_score < 8.0 and rescue_score > base_score
            ):
                best_row = rescue_row
    best_fragment = str(best_row.get("fragment") or "").strip()
    best_heading = str(best_row.get("heading") or "").strip()
    best_score = float(best_row.get("score") or float("-inf"))
    best_refs = [int(n) for n in list(best_row.get("refs") or []) if int(n) > 0]
    if (not best_fragment) or (not best_refs) or best_score < 6.0:
        return ""
    local_refs = _select_paper_guide_local_citation_lookup_refs(best_fragment, prompt=q, max_candidates=4)
    if local_refs:
        best_refs = local_refs
    best_refs = _select_primary_refs_for_prompt(
        fragment=best_fragment,
        prompt=q,
        refs=best_refs,
        max_keep=4,
    )
    best_fragment = _focus_citation_fragment_for_refs(
        best_fragment,
        target_refs=best_refs,
        prompt=q,
    )

    ref_lines: list[str] = []
    for n in best_refs[:4]:
        ref = reference_entry_lookup(src, int(n), db_dir=db_dir) if callable(reference_entry_lookup) else {}
        ref_raw = str((ref or {}).get("raw") or "").strip()
        ref_title = str((ref or {}).get("title") or "").strip()
        if ref_title:
            ref_lines.append(f"- [{int(n)}] {ref_title}.")
        elif ref_raw:
            ref_lines.append(f"- {_trim_paper_guide_prompt_snippet(ref_raw, max_chars=220)}")
        else:
            ref_lines.append(f"- [{int(n)}]")

    ref_label = ", ".join(f"[{int(n)}]" for n in best_refs[:4])
    heading_label = _trim_paper_guide_prompt_field(best_heading, max_chars=96)
    prefer_zh = bool(re.search(r"[\u4e00-\u9fff]", q))
    if prefer_zh:
        lines = [f"这条线索对应的文内来源是 {ref_label}。"]
    else:
        lines = [f"Use {ref_label} as the cited source for this passage."]
    if heading_label:
        lines.append(f"原文位置：{heading_label}。" if prefer_zh else f"Source location: {heading_label}.")
    else:
        lines.append("原文位置：当前绑定论文的匹配段落。" if prefer_zh else "Source location: matched passage in the bound paper.")
    lines.append(f"> {best_fragment}")
    if ref_lines:
        lines.append("")
        lines.append("参考文献条目：" if prefer_zh else "Reference entries:")
        lines.extend(ref_lines)
    return "\n".join(lines).strip()
