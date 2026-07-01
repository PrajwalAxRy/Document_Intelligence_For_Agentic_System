"""In-memory BM25 index — build, score, and serialize (Milestone 3.2).

Uses the standard Okapi BM25 formula.  The index is built from a corpus of
(chunk_id, text) pairs and supports serialization to/from a plain dict so it
can be persisted alongside the parsed document artifacts.

BM25(q, d) = Σ_t IDF(t) * tf(t,d) * (k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))
IDF(t)     = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
"""

from __future__ import annotations

import math
import re
from collections import Counter


def _tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumeric boundaries (keeps numbers intact)."""
    return re.findall(r"[a-z0-9₹%.\-/]+", text.lower())


class BM25Index:
    """Okapi BM25 index over a fixed corpus of document chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunk_ids: list[str] = []
        self.doc_freqs: dict[str, int] = {}  # term → # of docs containing it
        self.tf: list[dict[str, float]] = []  # per-doc raw term frequencies
        self.doc_lengths: list[int] = []
        self.avgdl: float = 0.0
        self.N: int = 0

    # ── Build ──────────────────────────────────────────────────────────────────

    def build(self, corpus: list[tuple[str, str]]) -> None:
        """Build the index from a list of (chunk_id, text) pairs."""
        self.chunk_ids = []
        self.tf = []
        self.doc_lengths = []
        self.doc_freqs = {}

        tokenized: list[list[str]] = []
        for chunk_id, text in corpus:
            tokens = _tokenize(text)
            tokenized.append(tokens)
            self.chunk_ids.append(chunk_id)
            self.doc_lengths.append(len(tokens))

        self.N = len(corpus)
        self.avgdl = (sum(self.doc_lengths) / self.N) if self.N > 0 else 1.0

        for tokens in tokenized:
            counter = Counter(tokens)
            self.tf.append(dict(counter))
            for term in counter:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

    # ── Query ──────────────────────────────────────────────────────────────────

    def idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score_doc(self, term_idfs: list[tuple[str, float]], doc_idx: int) -> float:
        tf_doc = self.tf[doc_idx]
        dl = self.doc_lengths[doc_idx]
        total = 0.0
        for term, idf_val in term_idfs:
            tf = tf_doc.get(term, 0)
            if tf == 0:
                continue
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            total += idf_val * numerator / denominator
        return total

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Return (chunk_id, bm25_score) sorted by descending score.

        Only documents containing at least one query term are scored.
        """
        if self.N == 0:
            return []
        terms = _tokenize(query)
        term_idfs = [(t, self.idf(t)) for t in set(terms)]

        # Collect candidate document indices (those with at least one query term)
        candidates: set[int] = set()
        for term, _ in term_idfs:
            for i, tf_doc in enumerate(self.tf):
                if term in tf_doc:
                    candidates.add(i)

        ranked = sorted(
            ((i, self.score_doc(term_idfs, i)) for i in candidates),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        return [(self.chunk_ids[i], s) for i, s in ranked]

    # ── Serialization ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, object]:
        return {
            "k1": self.k1,
            "b": self.b,
            "chunk_ids": self.chunk_ids,
            "doc_freqs": self.doc_freqs,
            "tf": self.tf,
            "doc_lengths": self.doc_lengths,
            "avgdl": self.avgdl,
            "N": self.N,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> BM25Index:
        idx = cls(k1=float(d["k1"]), b=float(d["b"]))  # type: ignore[arg-type]
        idx.chunk_ids = d["chunk_ids"]  # type: ignore[assignment]
        idx.doc_freqs = d["doc_freqs"]  # type: ignore[assignment]
        idx.tf = d["tf"]  # type: ignore[assignment]
        idx.doc_lengths = d["doc_lengths"]  # type: ignore[assignment]
        idx.avgdl = float(d["avgdl"])  # type: ignore[arg-type]
        idx.N = int(d["N"])  # type: ignore[call-overload]
        return idx
