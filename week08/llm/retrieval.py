"""BM25、向量候选与 Reciprocal Rank Fusion（RRF）。

BM25 使用 jieba 做中文分词；RRF 只依赖名次，不把不同量纲的
cosine score 与 BM25 score 错误地直接相加。
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter

import jieba

from .vector_store import SearchResult

jieba.setLogLevel(logging.WARNING)


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if token and re.search(r"[\w\u4e00-\u9fff]", token, flags=re.UNICODE):
            tokens.append(token)
    return tokens


class BM25Index:
    """教学版 BM25：k1=1.5、b=0.75，过滤在评分前完成。"""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 参数必须满足 k1>0 且 0<=b<=1")
        self.k1 = k1
        self.b = b
        self._documents: dict[str, tuple[SearchResult, list[str]]] = {}
        self._doc_freq: Counter = Counter()
        self._avg_length = 0.0

    def count(self) -> int:
        return len(self._documents)

    def clear(self) -> None:
        self._documents.clear()
        self._doc_freq.clear()
        self._avg_length = 0.0

    def upsert_many(self, records: list[dict]) -> None:
        for record in records:
            metadata = dict(record.get("metadata", {}))
            result = SearchResult(record["id"], record["text"], 0.0, metadata)
            tokens = tokenize(f"{metadata.get('title', '')} {record['text']}")
            self._documents[record["id"]] = (result, tokens)
        self._rebuild_stats()

    def _rebuild_stats(self) -> None:
        self._doc_freq.clear()
        for _, tokens in self._documents.values():
            self._doc_freq.update(set(tokens))
        self._avg_length = (
            sum(len(tokens) for _, tokens in self._documents.values()) / len(self._documents)
            if self._documents else 0.0
        )

    def search(
        self, query: str, *, top_k: int = 5, min_score: float = 0.0,
        min_coverage: float = 0.5, category: str | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage 必须在 0 与 1 之间")
        query_tokens = tokenize(query)
        if not query_tokens or not self._documents:
            return []
        unique_query_tokens = set(query_tokens)
        results = []
        total_docs = len(self._documents)
        for result, doc_tokens in self._documents.values():
            if category is not None and result.metadata.get("category") != category:
                continue
            frequencies = Counter(doc_tokens)
            doc_length = len(doc_tokens)
            score = 0.0
            for token in query_tokens:
                tf = frequencies.get(token, 0)
                if not tf:
                    continue
                df = self._doc_freq.get(token, 0)
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / max(self._avg_length, 1e-9))
                score += idf * tf * (self.k1 + 1) / denominator
            # 无词法命中必须排除；通用词只覆盖很小一部分问法时也不进入生成。
            coverage = len(unique_query_tokens & set(frequencies)) / len(unique_query_tokens)
            if score > 0 and score >= min_score and coverage >= min_coverage:
                results.append(SearchResult(
                    result.id, result.text, score,
                    {**result.metadata, "bm25_score": score, "query_coverage": coverage},
                ))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]


def reciprocal_rank_fusion(
    rankings: list[tuple[str, list[SearchResult]]], *, top_k: int = 5, k: int = 60,
) -> list[SearchResult]:
    """RRF score = Σ 1/(k+rank)，rank 从 1 开始；同时保留来源轨迹。"""
    if top_k <= 0 or k <= 0:
        raise ValueError("top_k 与 RRF k 必须大于 0")
    fused: dict[str, dict] = {}
    for source, ranking in rankings:
        for rank, result in enumerate(ranking, 1):
            entry = fused.setdefault(result.id, {"result": result, "score": 0.0, "sources": []})
            entry["score"] += 1.0 / (k + rank)
            entry["sources"].append(f"{source}#{rank}")
    results = [
        SearchResult(
            id=entry["result"].id, text=entry["result"].text, score=entry["score"],
            metadata={**entry["result"].metadata, "rrf_sources": entry["sources"]},
        )
        for entry in fused.values()
    ]
    results.sort(key=lambda item: item.score, reverse=True)
    return results[:top_k]


class HybridSearch:
    """向量与 BM25 各自扩大候选，再用 RRF 融合。"""

    def __init__(self, vector_store, bm25_index: BM25Index, embedding_client):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedding_client = embedding_client

    def search(
        self, query: str, *, top_k: int = 5, candidate_k: int = 20,
        min_score: float = 0.35, bm25_min_coverage: float = 0.5,
        category: str | None = None,
    ) -> list[SearchResult]:
        candidate_k = max(candidate_k, top_k)
        query_vector = self.embedding_client.embed([query]).embeddings[0]
        vector_results = self.vector_store.search(
            query_vector, top_k=candidate_k, min_score=min_score, category=category,
        )
        bm25_results = self.bm25_index.search(
            query, top_k=candidate_k, min_coverage=bm25_min_coverage, category=category,
        )
        return reciprocal_rank_fusion([
            ("vector", vector_results), ("bm25", bm25_results),
        ], top_k=top_k)
