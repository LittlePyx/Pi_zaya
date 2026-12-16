from __future__ import annotations

import copy
from collections.abc import Sequence

from .dense_retriever import DenseRetriever, QueryEmbedder
from .embedding_vectors import Embedding, normalize_embedding
from .retrieval_source_scope import RetrievalSourceScope
from .source_filters import text_candidate


class TextDenseRetriever(DenseRetriever):
    """Use the frozen cosine kernel on eligible text even for an older mixed snapshot."""

    def __init__(
        self, chunks: list[dict], chunk_embeddings: Sequence[Embedding], embed_query: QueryEmbedder,
        *, min_score: float = 0.0,
    ) -> None:
        super().__init__(chunks, chunk_embeddings, embed_query, min_score=min_score)
        # Preserve all input positions and vectors for exact ties and scoped lookup.
        self._eligible_indices = tuple(
            i for i in self._eligible_indices if text_candidate(self._chunks[i].get("meta"))
        )


class SourceScopedDenseRetriever(TextDenseRetriever):
    """Keep the frozen full-index kernel; score only explicitly selected chunks."""

    def search_scoped(
        self, query: str, *, source_paths: Sequence[str], top_k: int = 6,
    ) -> list[dict]:
        scope = RetrievalSourceScope.from_paths(source_paths)
        indices = tuple(idx for idx in self._eligible_indices if scope.contains(self._chunks[idx]))
        if not str(query or "").strip() or not indices:
            return []
        vector = normalize_embedding(self._embed_query(query.strip()), expected_dim=self._dimension)
        scores = sorted(
            (item for item in self._scalar_scores(vector, indices) if item[0] >= self._min_score),
            key=lambda item: (item[0], -item[1]), reverse=True,
        )
        return [
            {
                "id": self._chunks[idx].get("id", str(idx)),
                "text": self._chunks[idx].get("text", ""),
                "meta": copy.deepcopy(self._chunks[idx].get("meta", {})),
                "score": score,
                "dense_score": score,
            }
            for score, idx in scores[:max(1, int(top_k))]
        ]
