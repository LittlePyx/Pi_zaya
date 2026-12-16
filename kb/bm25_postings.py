"""Exact sparse evaluation of rank_bm25's Okapi expression for long, reused indexes."""
from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Iterable
from itertools import chain, repeat

import numpy as np
from rank_bm25 import BM25Okapi


class _PostedOkapi(BM25Okapi):
    """Build the two exact lookup directions together for a large library.

    rank-bm25 0.2.2 calls _initialize before computing IDF. Keep the order
    of first occurrence, lengths and all empty rows identical to Okapi.
    """

    def _initialize(self, corpus):
        vocabulary: dict[str, tuple[str, array]] = {}
        for i, tokens in enumerate(corpus):
            self.doc_len.append(len(tokens))
            row = {}
            for word, count in Counter(tokens).items():
                # Use one string per term across this index only. A process-
                # wide intern table could outlive the user's library.
                found = vocabulary.get(word)
                if found is None:
                    data = array("I")
                    vocabulary[word] = (word, data)
                else:
                    word, data = found
                data.append(i)
                data.append(count)
                row[word] = count
            self.doc_freqs.append(row)
        self.corpus_size = len(self.doc_len)
        self.avgdl = sum(self.doc_len) / self.corpus_size
        self.postings = {word: entry[1] for word, entry in vocabulary.items()}
        return {word: len(data) // 2 for word, data in self.postings.items()}


def build_okapi(rows: Iterable[list[str]], *, large: bool) -> BM25Okapi | None:
    """Process a row at a time, preserving ordinal positions before the first term."""
    rows = iter(rows)
    for i, tokens in enumerate(rows):
        if tokens:
            engine = _PostedOkapi if large else BM25Okapi
            return engine(chain(repeat((), i), (tokens,), rows))
    return None


def stable_top_indices(scores: np.ndarray, count: int) -> list[int]:
    """Match stable descending sort, including ties at the cutoff and zero tails."""
    limit = max(1, count)
    if len(scores) < 2048 or limit * 8 >= len(scores) or np.isnan(scores).any():
        return np.argsort(-scores, kind="stable")[:limit].tolist()
    threshold = np.partition(scores, len(scores) - limit)[-limit]
    stronger = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)[:limit - len(stronger)]
    order = np.argsort(-scores[stronger], kind="stable")
    return stronger[order].tolist() + tied.tolist()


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
        if isinstance(index, _PostedOkapi):
            self._postings = index.postings
            return
        postings: dict[str, array] = {}
        for i, row in enumerate(index.doc_freqs):
            for term, count in row.items():
                data = postings.get(term)
                if data is None:
                    data = postings[term] = array("I")
                data.append(i)
                data.append(count)
        self._postings = postings

    def rows(self, terms: set[str]) -> set[int]:
        """Read row numbers for a handful of alternate source spellings."""
        found = set()
        for term in terms:
            if data := self._postings.get(term):
                found.update(data[::2])
        return found

    def scores(self, tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self._size)
        for token in tokens:
            weight = self._idf.get(token)
            if not weight:
                continue
            positions, freq = np.frombuffer(self._postings[token], dtype=np.uintc).reshape(-1, 2).T
            scores[positions] += weight * (freq * (self._k1 + 1) / (freq + self._length_term[positions]))
        return scores
