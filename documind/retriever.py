"""Hybrid retrieval: dense vector search + BM25 keyword search, merged with Reciprocal Rank Fusion."""
import math
import re
from collections import Counter
from typing import Dict, List, Optional

from langchain_core.documents import Document

STOP = set("a an and are as at be by for from has have how in is it its of on or that the this to was were what when where which who why with do does did can could should would about into than then there their they them these those i you we".split())


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    """Small, dependency-free BM25 (Okapi) implementation."""

    def __init__(self, docs: List[Document], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tokens = [tokenize(d.page_content) for d in docs]
        self.tf = [Counter(t) for t in self.tokens]
        self.len = [len(t) for t in self.tokens]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df = Counter(tok for t in self.tokens for tok in set(t))
        n = len(docs)
        self.idf = {tok: math.log(1 + (n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}

    def top(self, query: str, k: int) -> List[Document]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for tok in q:
                f = tf.get(tok, 0)
                if f:
                    s += self.idf.get(tok, 0.0) * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1)))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [self.docs[i] for _, i in scored[:k]]


def rrf(rank_lists: List[List[Document]], k: int = 60) -> List[Document]:
    """Reciprocal Rank Fusion: score(d) = sum 1 / (k + rank)."""
    scores: Dict[str, float] = {}
    by_id: Dict[str, Document] = {}
    for ranking in rank_lists:
        for rank, doc in enumerate(ranking, start=1):
            cid = doc.metadata["chunk_id"]
            by_id[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return [by_id[c] for c in sorted(scores, key=scores.get, reverse=True)]


class Retriever:
    MODES = ("hybrid", "dense", "keyword")

    def __init__(self, library, mode: str = "hybrid", top_k: int = 5, fetch_k: int = 24):
        assert mode in self.MODES, f"mode must be one of {self.MODES}"
        self.library, self.mode, self.top_k, self.fetch_k = library, mode, top_k, fetch_k
        self._bm25: Dict[tuple, BM25] = {}

    def _keyword_index(self, doc_ids: Optional[List[str]]) -> BM25:
        key = (tuple(sorted(doc_ids or [])), self.library.count())   # rebuilt when the library changes
        if key not in self._bm25:
            self._bm25 = {key: BM25(self.library.all_chunks(doc_ids))}
        return self._bm25[key]

    def retrieve(self, query: str, doc_ids: Optional[List[str]] = None) -> List[Document]:
        if self.mode == "dense":
            return self.library.dense(query, self.top_k, doc_ids)
        keyword = self._keyword_index(doc_ids).top(query, self.fetch_k)
        if self.mode == "keyword":
            return keyword[:self.top_k]
        dense = self.library.dense(query, self.fetch_k, doc_ids)
        return rrf([dense, keyword])[:self.top_k]
