from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import cached_property, lru_cache
import math
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .acronym_glossary import build_corpus_acronym_glossary, expand_query_with_acronym_glossary
from .bm25_postings import BM25Postings, build_okapi, stable_top_indices
from .evidence_questions import QuestionPart
from .retrieval_query_terms import DIRECT_PROMPT_STOP_TOKENS
from .scientific_symbols import add_symbol_scores, requested_symbols
from .source_filters import text_candidate
from .tokenize import tokenize


_TABLE_QUERY_RE = re.compile(
    r"(?:\b(?:table|tabular|highest|lowest|best|worst|maximum|minimum|compare|comparison|"
    r"PSNR|SSIM|LPIPS|RMSE|NMSE|MSE|MAE|SNR|FID|mAP|F1|AUC|IoU|Dice|FPS|FLOPs|GFLOPs|MACs|Params?|"
    r"Latency|Time|Speed|Throughput|Bandwidth|WER|CER|BLEU|ROUGE)\b|"
    r"表格|表中|最高|最低|最好|最差|最大|最小|比较|对比|参数量|算力|吞吐)",
    flags=re.I,
)
_TABLE_COMPARISON_RE = re.compile(
    r"(?:\b(?:highest|lowest|best|worst|maximum|minimum|compare|comparison|rank|ranking)\b|"
    r"最高|最低|最好|最差|最大|最小|比较|对比|排名)",
    flags=re.I,
)
_TABLE_METHOD_QUERY_RE = re.compile(
    r"\b(?:method|model|network|algorithm|architecture)\b|方法|模型|网络|算法|架构",
    flags=re.I,
)
_TABLE_BENCHMARK_QUERY_RE = re.compile(
    r"\b(?:benchmark|leaderboard|test\s+set|dataset)\b|基准|榜单|测试集|数据集",
    flags=re.I,
)
_TABLE_VARIANT_QUERY_RE = re.compile(
    r"\b(?:ablation|blocks?|layers?|depth|width|variant|setting|configuration|component|activation|sigma|"
    r"sampling\s+ratio|CS\s+ratio|SR|patch(?:es)?)\b|"
    r"消融|块数|层数|深度|宽度|变体|设置|配置|组件|激活|采样率",
    flags=re.I,
)
_EXPLICIT_METRIC_EXCLUSION_RE = re.compile(
    r"(?:(?:不展开|不谈|不讲|不讨论|不要讨论|不要展开|不要涉及|排除|忽略|略去|无需展开)[^。；;\n]{0,24}?(?:性能|指标|实验|跑分|定量|数值|结果)"
    r"|\b(?:without|exclude|excluding|ignore|ignoring|omit|do\s+not\s+discuss|don't\s+discuss)\b[^.;\n]{0,36}?\b(?:metrics?|performance|quantitative|benchmarks?|experimental\s+results?)\b)",
    flags=re.I,
)
_POSITIVE_TABLE_OR_METRIC_RE = re.compile(
    r"(?:\b(?:table|tabular|highest|lowest|best|worst|maximum|minimum|runner-up|second-best|"
    r"PSNR|SSIM|LPIPS|RMSE|NMSE|MSE|MAE|SNR|FID|mAP|F1|AUC|IoU|Dice|FPS|FLOPs|GFLOPs|MACs|Params?|"
    r"Latency|Runtime|Throughput|Bandwidth|WER|CER|BLEU|ROUGE|dB)\b|"
    r"表格|表中|表内|最高|次高|最低|最好|最差|最大|最小|参数量|算力|吞吐|帧率|信噪比|峰值信噪比|耗时|延迟)",
    flags=re.I,
)
_CONCEPTUAL_NON_TABLE_QUERY_RE = re.compile(
    r"(?:场景表示|三维表示|表示方式|表示名称|前向成像|成像公式|前向模型|公式|方程|推导|变量|符号|物理含义|物理意义|核心原理|工作原理|基本原理|基本区别|机制|架构设计"
    r"|\b(?:scene\s+representations?|forward\s+(?:imaging|model)|image\s+formation|equations?|formulae?|variables?|symbols?|notation|physical\s+meaning|mechanism|principle)\b)",
    flags=re.I,
)


def query_excludes_table_metrics(query: object) -> bool:
    return bool(_EXPLICIT_METRIC_EXCLUSION_RE.search(str(query or "")))


def query_prefers_prose_over_table_metrics(query: object) -> bool:
    q_str = str(query or "").strip()
    if not q_str:
        return False
    if query_excludes_table_metrics(q_str):
        return True
    if _POSITIVE_TABLE_OR_METRIC_RE.search(q_str):
        return False
    return bool(_CONCEPTUAL_NON_TABLE_QUERY_RE.search(q_str))

_TABLE_FIELD_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:LPIPS|PSNR|SSIM|RMSE|NMSE|MSE|MAE|SNR|FID|"
    r"mAP(?:@[.\d:]+)?|AP(?:50|75)?|F1|AUC|IoU|Dice|Accuracy|Precision|Recall|"
    r"FPS|FLOPs|GFLOPs|MACs|Params?|Latency|Time|CPU|GPU|Speed|Throughput|Bandwidth|"
    r"Resolution|Wavelength|Threshold|Contrast|WER|CER|BLEU|ROUGE|Sampling\s+Ratio|CS\s+Ratio|SR)"
    r"(?![A-Za-z0-9])",
    flags=re.I,
)


def _table_field_terms(value: object) -> set[str]:
    return {
        re.sub(r"\s+", " ", str(match.group(0) or "").strip().lower())
        for match in _TABLE_FIELD_RE.finditer(str(value or ""))
        if str(match.group(0) or "").strip()
    }


def _table_identity_surface(value: object) -> str:
    text = re.sub(r"\[[^\]]+\]", " ", str(value or ""))
    text = text.replace("$", "").replace("^", "").replace("{", "").replace("}", "")
    return re.sub(r"[^a-z0-9+]+", " ", text.lower()).strip()


def _query_names_table_row(query: object, row_label: object) -> bool:
    query_surface = _table_identity_surface(query)
    label_surface = _table_identity_surface(row_label)
    if not query_surface or not label_surface:
        return False
    return bool(
        re.search(
            rf"(?<![a-z0-9+]){re.escape(label_surface)}(?![a-z0-9+])",
            query_surface,
        )
    )


@dataclass
class Hit:
    score: float
    text: str
    meta: dict
    chunk_id: str


_ZERO_IDF_STOP = DIRECT_PROMPT_STOP_TOKENS | {
    "was", "were", "did", "do", "each", "under", "has", "had", "have", "its", "their", "other",
    "when", "who", "there", "these", "those",
}
_CJK_PROMPT = re.compile(r"为什么|是多少|是什么|多少|什么|怎么|如何|是否|哪些|请问|这篇|论文|文章")


def _half_corpus_scores(index: BM25Okapi, tokens: list[str], query: str, chunks: list[dict]):
    """Recover literal overlap only when all known terms have exactly zero IDF."""
    if index.corpus_size % 2 or any(index.idf.get(token, 0) != 0 for token in tokens):
        return None
    # Only rescue a complete lexical match. A generic subset of an expanded
    # query would otherwise cast a full extra vote in reciprocal rank fusion.
    content = _CJK_PROMPT.sub(" ", query)
    terms = set(tokens if content == query else tokenize(content)) - _ZERO_IDF_STOP
    if not terms or any(index.idf.get(t) != 0 for t in terms):
        return None
    # Chinese is indexed one character at a time. Check actual adjacency.
    phrases = re.findall(r"[\u4e00-\u9fff]{2,}", content)
    if not phrases and not any(len(t) >= 2 and not t.isdecimal() for t in terms):
        return None
    # For df = N/2 the positive BM25 IDF log(1 + (N-df+.5)/(df+.5))
    # equals log(2). Keep the shared index unchanged across concurrent queries.
    scorer = copy.copy(index)
    scorer.idf = dict.fromkeys(terms, math.log(2.0))
    scores = scorer.get_scores([t for t in tokens if t in terms])
    for i, freq in enumerate(index.doc_freqs):
        if scores[i] and (any(t not in freq for t in terms) or any(p not in chunks[i]["text"] for p in phrases)):
            scores[i] = 0.0
    return scores


class BM25Retriever:
    def __init__(self, chunks: list[dict]) -> None:
        # New users may run the app before ingesting any Markdown into the DB.
        # BM25Okapi cannot be initialized with an empty corpus, so we treat empty DB as "no hits".
        self._chunks = list(chunks or [])
        large = len(self._chunks) >= 512
        self._bm25 = build_okapi((tokenize(c.get("text", "")) for c in self._chunks), large=large)
        self._acronym_glossary: dict | None = None
        if self._bm25 is not None and float(getattr(self._bm25, "average_idf", 0.0) or 0.0) <= 0.0:
            corpus_size = len(self._chunks)
            doc_freqs = getattr(self._bm25, "doc_freqs", [])
            df_by_term: dict[str, int] = {}
            for doc_freq in doc_freqs:
                for term in doc_freq:
                    df_by_term[term] = df_by_term.get(term, 0) + 1
            self._bm25.idf = {
                term: math.log(1.0 + (corpus_size + 0.5) / (df + 0.5))
                for term, df in df_by_term.items()
            }
        self._postings = BM25Postings(self._bm25) if self._bm25 is not None and large else None
        self._unready = []
        self._tables = []
        for i, chunk in enumerate(self._chunks):
            meta = chunk.get("meta") or {}
            if not text_candidate(meta):
                self._unready.append(i)
            elif str(meta.get("structured_kind") or "").strip().lower() in {"table_row", "table_metric"}:
                self._tables.append(i)

    @property
    def is_empty(self) -> bool:
        return self._bm25 is None

    @cached_property
    def source_positions(self):
        from .retrieval_source_scope import source_positions

        return source_positions(self._chunks)

    @cached_property
    def _papers(self):
        from .evidence_source_focus import PaperPostings

        return PaperPostings(self._chunks)

    @cached_property
    def _paper_titles(self) -> dict[str, str]:
        from .evidence_title import paper_titles

        return paper_titles(self._chunks, self._papers.rows)

    def named_paper(self, question: str) -> tuple[list[dict], str] | None:
        """Resolve only explicit, unique titles in the current index."""
        from .evidence_title import split_title

        if parsed := split_title(question):
            title, prompt = parsed
            if source := self._paper_titles.get(title):
                return [copy.deepcopy(self._chunks[i]) for i in self._papers.rows[source]], prompt
        return None

    @cached_property
    def numbered_figures(self):
        from .numbered_figures import index_figures

        return index_figures(self._chunks)

    @cached_property
    def numbered_estimates(self):
        from .numbered_estimates import index_estimates

        return index_estimates(self._chunks)

    @cached_property
    def passage_features(self):
        from .evidence_priorities import passage_features

        return lru_cache(maxsize=256)(passage_features) if self._postings else passage_features

    def paper_candidates(
        self, parts: list[QuestionPart], hits: list[dict], order: list[int], top_k: int,
    ) -> tuple[list[dict], list[dict[str, float]]]:
        if not self._bm25:
            return [], []
        return self._papers.expand(parts, hits, order, top_k, chunks=self._chunks,
                                   frequencies=self._bm25.doc_freqs, idf=self._bm25.idf)

    def expand_query_acronyms(self, query: str, *, max_variants: int = 2) -> list[str]:
        if not self._chunks or not str(query or "").strip():
            return []
        if self._acronym_glossary is None:
            self._acronym_glossary = build_corpus_acronym_glossary(self._chunks)
        return expand_query_with_acronym_glossary(query, self._acronym_glossary, max_variants=max_variants)

    def search(self, query: str, top_k: int = 6) -> list[dict]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        recovered = _half_corpus_scores(self._bm25, q, query, self._chunks)
        if recovered is not None:
            adjusted_scores = recovered
        elif self._postings is not None:
            adjusted_scores = self._postings.scores(q)
        else:
            adjusted_scores = self._bm25.get_scores(q)
        if symbols := requested_symbols(query):
            add_symbol_scores(adjusted_scores, symbols, self._chunks, self._bm25, self._postings)
        adjusted_scores[self._unready] = -np.inf
        query_tokens = {str(token or "").lower() for token in q if str(token or "").strip()}
        excludes_metrics = query_excludes_table_metrics(query)
        prefers_prose = query_prefers_prose_over_table_metrics(query)
        if prefers_prose:
            metric_damp = 0.28 if excludes_metrics else 0.45
            row_damp = 0.38 if excludes_metrics else 0.60
            for idx in self._tables:
                chunk = self._chunks[idx]
                if adjusted_scores[idx] <= 0.0:
                    continue
                meta = chunk.get("meta") or {}
                if meta.get("evidence_ready") is False:
                    continue
                kind = str(meta.get("structured_kind") or "").strip().lower()
                if kind == "table_metric":
                    adjusted_scores[idx] *= metric_damp
                elif kind == "table_row":
                    adjusted_scores[idx] *= row_damp
        elif _TABLE_QUERY_RE.search(str(query or "")):
            comparison_intent = bool(_TABLE_COMPARISON_RE.search(str(query or "")))
            method_intent = bool(_TABLE_METHOD_QUERY_RE.search(str(query or "")))
            benchmark_intent = bool(_TABLE_BENCHMARK_QUERY_RE.search(str(query or "")))
            variant_intent = bool(_TABLE_VARIANT_QUERY_RE.search(str(query or "")))
            for idx in self._tables:
                chunk = self._chunks[idx]
                meta = chunk.get("meta") or {}
                if meta.get("evidence_ready") is False:
                    continue
                kind = str(meta.get("structured_kind") or "").strip().lower()
                if kind == "table_metric":
                    label_tokens = {
                        str(token or "").lower()
                        for token in tokenize(str(meta.get("table_metric_label") or ""))
                        if str(token or "").strip()
                    }
                    overlap_ratio = (
                        len(label_tokens.intersection(query_tokens)) / len(label_tokens)
                        if label_tokens
                        else 0.0
                    )
                    if adjusted_scores[idx] <= 0.0 and overlap_ratio <= 0.0:
                        continue
                    adjusted_scores[idx] = adjusted_scores[idx] * 1.35 + (0.9 if comparison_intent else 0.08)
                    if label_tokens:
                        adjusted_scores[idx] += 3.5 * overlap_ratio
                        if overlap_ratio >= 0.999:
                            adjusted_scores[idx] += 0.5 + (0.8 * min(4, len(label_tokens)))
                    subject_kind = str(meta.get("table_subject_kind") or "").strip().lower()
                    if subject_kind == "method" and not variant_intent:
                        adjusted_scores[idx] += (
                            7.0
                            if method_intent or benchmark_intent
                            else (2.5 if comparison_intent else 0.0)
                        )
                    elif subject_kind == "variant":
                        if variant_intent:
                            adjusted_scores[idx] += 4.0
                        elif method_intent or benchmark_intent:
                            adjusted_scores[idx] -= 3.0
                        elif comparison_intent:
                            adjusted_scores[idx] -= 1.0
                elif kind == "table_row":
                    if adjusted_scores[idx] <= 0.0:
                        continue
                    adjusted_scores[idx] = adjusted_scores[idx] * 1.18 + (0.02 if comparison_intent else 0.04)
                    # A named row plus several requested fields is a lookup of
                    # that row, not an extrema/comparison over one metric.  A
                    # table_metric chunk intentionally contains one complete
                    # column and can otherwise outrank the only chunk that has
                    # all requested values (for example quality, runtime and
                    # FPS for one model).
                    row_label_tokens = {
                        str(token or "").lower()
                        for token in tokenize(str(meta.get("table_row_label") or ""))
                        if str(token or "").strip()
                    }
                    row_label_overlap = row_label_tokens.intersection(query_tokens)
                    query_fields = _table_field_terms(query)
                    row_field_overlap = query_fields.intersection(_table_field_terms(chunk.get("text") or ""))
                    if (
                        row_label_tokens
                        and len(row_label_overlap) / len(row_label_tokens) >= 0.5
                        and len(row_field_overlap) >= 2
                    ):
                        adjusted_scores[idx] += 3.0 + (1.15 * min(4, len(row_field_overlap)))
                        if _query_names_table_row(query, meta.get("table_row_label") or ""):
                            adjusted_scores[idx] += 2.0
        # Domain-agnostic exact row + column-header joint lookup across all scientific tables
        for idx in self._tables if not excludes_metrics else ():
            chunk = self._chunks[idx]
            if adjusted_scores[idx] <= 0.0:
                continue
            meta = chunk.get("meta") or {}
            if meta.get("evidence_ready") is False or str(meta.get("structured_kind") or "").strip().lower() != "table_row":
                continue
            row_label = str(meta.get("table_row_label") or "").strip()
            table_headers = list(meta.get("table_headers") or [])
            if not row_label or len(table_headers) < 2 or not _query_names_table_row(query, row_label):
                continue
            header_boost = 0.0
            for hdr in table_headers[1:]:
                hdr_toks = {
                    str(t).lower()
                    for t in tokenize(str(hdr or ""))
                    if len(str(t)) >= 3 and str(t).lower() not in {"and", "for", "the", "with", "per"}
                }
                if not hdr_toks:
                    continue
                inter = hdr_toks.intersection(query_tokens)
                if not inter:
                    continue
                ratio = len(inter) / len(hdr_toks)
                if ratio >= 0.999:
                    header_boost += 3.6 + 1.1 * min(3, len(hdr_toks))
                elif ratio >= 0.5:
                    header_boost += 2.0 * ratio
            if header_boost > 0.0:
                adjusted_scores[idx] = adjusted_scores[idx] * 1.15 + min(11.0, header_boost)
        # If nothing matches (common for cross-lingual queries), don't return arbitrary documents.
        if np.max(adjusted_scores) <= 0.0:
            return []
        idxs = stable_top_indices(adjusted_scores, top_k)
        hits: list[dict] = []
        for i in idxs:
            if not math.isfinite(adjusted_scores[i]) or (recovered is not None and adjusted_scores[i] <= 0.0):
                break
            c = self._chunks[i]
            if (c.get("meta") or {}).get("evidence_ready") is False:
                continue
            hits.append(
                {
                    "score": float(adjusted_scores[i]),
                    "id": c.get("id", str(i)),
                    "text": c.get("text", ""),
                    # Callers enrich hit metadata in place.  Keep the cached
                    # corpus immutable so one conversation cannot leak state
                    # into a later retrieval.
                    "meta": copy.deepcopy(c.get("meta", {})),
                }
            )
        return hits


class TurnBM25Retriever(BM25Retriever):
    """An index built for one offline multi-question request, never shared across turns."""

    def __init__(self, chunks: list[dict]) -> None:
        super().__init__(chunks)
        self._rankings: dict[str, tuple[int, list[dict]]] = {}

    def search(self, query: str, top_k: int = 6) -> list[dict]:
        if not (1 <= top_k <= 120 and isinstance(query, str) and 0 < len(query) <= 1600):
            return super().search(query, top_k)
        known = self._rankings.get(query)
        if known is None or known[0] < top_k:
            rows = super().search(query, top_k)
            if known is None and len(self._rankings) >= 24:
                return rows
            self._rankings[query] = (top_k, rows)
        else:
            # stable_top_indices resolves the cutoff deterministically. A
            # shorter request may take a prefix, never the other way round.
            rows = known[1][:top_k]
        # Rerankers and quote binding enrich metadata in place. Keep the
        # raw ranking private even for the first caller.
        return [{**row, "meta": copy.deepcopy(row["meta"])} for row in rows]
