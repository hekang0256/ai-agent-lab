"""可配置的 Advanced RAG：vector / bm25 / hybrid / multi_query / parent_child。

默认不启用改写和重排；每种增强都可单独消融，避免把收益错误归因。
"""
from __future__ import annotations

from .chunking import chunk_documents
from .document import SourceDocument
from .parent_child import assemble_parents, build_parent_child
from .query import RuleBasedQueryProcessor
from .rag import IndexStats, RAGService
from .rerank import HeuristicReranker
from .retrieval import BM25Index, HybridSearch, reciprocal_rank_fusion

MODES = {"vector", "bm25", "hybrid", "multi_query", "parent_child"}


class AdvancedRAGService(RAGService):
    def __init__(
        self, store, *, embedding_client=None, llm_client=None,
        query_processor=None, reranker=None, mode: str = "hybrid",
        rewrite: bool = False, use_rerank: bool = False,
        candidate_k: int = 12, parent_size: int = 360,
        child_size: int = 100, child_overlap: int = 20,
        bm25_min_coverage: float = 0.5,
        **kwargs,
    ):
        if mode not in MODES:
            raise ValueError(f"未知检索模式 {mode}，可选 {sorted(MODES)}")
        super().__init__(
            store, embedding_client=embedding_client, llm_client=llm_client, **kwargs,
        )
        self.mode = mode
        self.rewrite = rewrite
        self.use_rerank = use_rerank
        self.candidate_k = candidate_k
        self.bm25_min_coverage = bm25_min_coverage
        self.parent_size = parent_size
        self.child_size = child_size
        self.child_overlap = child_overlap
        self.query_processor = query_processor or RuleBasedQueryProcessor()
        self.reranker = reranker or HeuristicReranker()
        self.bm25 = BM25Index()
        self.hybrid = HybridSearch(self.store, self.bm25, self.embedding_client)
        self.parents = {}
        self.last_trace: dict = {}

    @staticmethod
    def _bm25_record(record: dict) -> dict:
        return {"id": record["id"], "text": record["text"], "metadata": record.get("metadata", {})}

    def index_documents(self, documents: list[SourceDocument], *, clear: bool = False) -> IndexStats:
        if clear:
            self.bm25.clear()
        if self.mode != "parent_child":
            stats = super().index_documents(documents, clear=clear)
            chunks = chunk_documents(documents, chunk_size=self.chunk_size, overlap=self.overlap)
            records = [self._to_record(chunk, []) for chunk in chunks]
            self.bm25.upsert_many([self._bm25_record(record) for record in records])
            return stats

        index = build_parent_child(
            documents, parent_size=self.parent_size,
            child_size=self.child_size, child_overlap=self.child_overlap,
        )
        self.parents = index.parents
        children = index.children
        ids = [child.id for child in children]
        if len(ids) != len(set(ids)):
            raise ValueError("Parent/Child ID 冲突")
        embedding_response = self.embedding_client.embed([child.embedding_text for child in children])
        records = [self._to_record(child, vector) for child, vector in zip(children, embedding_response.embeddings)]
        if clear:
            self.store.clear()
        if records:
            self.store.upsert_many(records)
            self.bm25.upsert_many([self._bm25_record(record) for record in records])
        return IndexStats(len(documents), len(children), embedding_response.total_tokens)

    def load_retrieval_state(self) -> None:
        """应用重启后从持久化记录重建进程内 BM25；Parent 文本随 metadata 保存。"""
        if not hasattr(self.store, "all"):
            return
        records = self.store.all()
        self.bm25.clear()
        self.bm25.upsert_many([self._bm25_record(record) for record in records])

    def _retrieve_single(
        self, query: str, mode: str, *, top_k: int,
        min_score: float, category: str | None,
    ):
        if mode == "bm25":
            return self.bm25.search(
                query, top_k=top_k, min_coverage=self.bm25_min_coverage, category=category,
            )
        if mode == "vector":
            vector = self.embedding_client.embed([query]).embeddings[0]
            return self.store.search(vector, top_k=top_k, min_score=min_score, category=category)
        if mode == "hybrid":
            return self.hybrid.search(
                query, top_k=top_k, candidate_k=self.candidate_k,
                min_score=min_score, bm25_min_coverage=self.bm25_min_coverage,
                category=category,
            )
        if mode == "parent_child":
            children = self.hybrid.search(
                query, top_k=self.candidate_k, candidate_k=self.candidate_k,
                min_score=min_score, bm25_min_coverage=self.bm25_min_coverage,
                category=category,
            )
            return assemble_parents(children, self.parents, top_k=top_k)
        raise ValueError(f"不支持的检索模式: {mode}")

    def retrieve(
        self, query: str, *, top_k: int | None = None,
        min_score: float | None = None, category: str | None = None,
        mode: str | None = None, rewrite: bool | None = None,
        rerank: bool | None = None,
    ):
        if not query.strip():
            raise ValueError("query 不能为空")
        selected_mode = mode or self.mode
        if selected_mode not in MODES:
            raise ValueError(f"未知检索模式: {selected_mode}")
        top_k = self.top_k if top_k is None else top_k
        min_score = self.min_score if min_score is None else min_score
        should_rewrite = self.rewrite if rewrite is None else rewrite
        should_rerank = self.use_rerank if rerank is None else rerank
        retrieval_query = self.query_processor.rewrite(query) if should_rewrite else query
        trace = {"mode": selected_mode, "original_query": query, "retrieval_query": retrieval_query}

        if selected_mode == "multi_query":
            queries = self.query_processor.multi_query(query, count=3)
            if should_rewrite:
                # Multi Query 必须保留原始问法，改写只作为一个候选，避免重复扩展。
                queries = list(dict.fromkeys([query, retrieval_query, *queries]))[:3]
            rankings = []
            for index, variant in enumerate(queries, 1):
                ranking = self._retrieve_single(
                    variant, "hybrid", top_k=self.candidate_k,
                    min_score=min_score, category=category,
                )
                rankings.append((f"multi_{index}", ranking))
            results = reciprocal_rank_fusion(rankings, top_k=top_k)
            trace["queries"] = queries
        else:
            results = self._retrieve_single(
                retrieval_query, selected_mode, top_k=top_k,
                min_score=min_score, category=category,
            )
            trace["queries"] = [retrieval_query]

        if should_rerank and results:
            before = [result.id for result in results]
            results = self.reranker.rerank(retrieval_query, results, top_k=top_k)
            trace["rerank"] = {"before": before, "after": [result.id for result in results]}
        trace["result_ids"] = [result.id for result in results]
        self.last_trace = trace
        return results

    def answer(self, *args, **kwargs):
        response = super().answer(*args, **kwargs)
        response.trace = self.last_trace
        return response
