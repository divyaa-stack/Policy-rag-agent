"""Hybrid retrieval: BM25 keyword search + dense similarity, fused with Reciprocal Rank Fusion."""
import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Chunk

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25, implemented from scratch."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / max(len(self.docs), 1)
        self.tf = [Counter(d) for d in self.docs]
        df = Counter(term for d in self.docs for term in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
            out[i] = sum(
                self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                for t in q if t in tf
            )
        return out


class DenseIndex:
    """Dense similarity. Uses sentence-transformers embeddings when installed,
    otherwise falls back to TF-IDF vectors so the project runs fully offline."""

    def __init__(self, docs: list[str], model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.kind = "embeddings"
            self.matrix = self._normalize(self.model.encode(docs))
        except Exception:
            self.model = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self.kind = "tfidf"
            self.matrix = self._normalize(self.model.fit_transform(docs).toarray())

    @staticmethod
    def _normalize(m) -> np.ndarray:
        m = np.asarray(m, dtype=float)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def scores(self, query: str) -> np.ndarray:
        if self.kind == "embeddings":
            q = self._normalize(self.model.encode([query]))
        else:
            q = self._normalize(self.model.transform([query]).toarray())
        return self.matrix @ q[0]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.bm25 = BM25(texts)
        self.dense = DenseIndex(texts)

    def search(self, query: str, top_k: int = 5, source_filter: str | None = None) -> list[tuple[Chunk, float]]:
        candidates = [i for i, c in enumerate(self.chunks) if source_filter in (None, c.source)]
        bm = self.bm25.scores(query)
        de = self.dense.scores(query)
        bm_rank = sorted(candidates, key=lambda i: -bm[i])
        de_rank = sorted(candidates, key=lambda i: -de[i])
        fused = reciprocal_rank_fusion([bm_rank, de_rank])
        best = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [(self.chunks[i], fused[i]) for i in best]
