"""Exact sparse evaluation of rank_bm25's Okapi expression for long, reused indexes."""
from __future__ import annotations

from array import array

import numpy as np
from rank_bm25 import BM25Okapi


class BM25Postings:
    """Keep (row, term frequency) only for rows containing a query term.

    Accumulate in the original token order, including repeats. Each posting
    contains each row once, so indexed addition cannot lose duplicate updates.
    """

    def __init__(self, index: BM25Okapi):
        self._size = index.corpus_size
        self._k1 = index.k1
        self._idf = index.idf
        self._length_term = index.k1 * (1 - index.b + index.b * np.array(index.doc_len) / index.avgdl)
        postings: dict[str, array] = {}
        for i, row in enumerate(index.doc_freqs):
            for term, count in row.items():
                data = postings.get(term)
                if data is None:
                    data = postings[term] = array("I")
                data.append(i)
                data.append(count)
        self._postings = postings

    def scores(self, tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self._size)
        for token in tokens:
            weight = self._idf.get(token)
            if not weight:
                continue
            positions, freq = np.frombuffer(self._postings[token], dtype=np.uintc).reshape(-1, 2).T
            scores[positions] += weight * (freq * (self._k1 + 1) / (freq + self._length_term[positions]))
        return scores
