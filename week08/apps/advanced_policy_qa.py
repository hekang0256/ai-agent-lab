"""Advanced RAG CLI：同一生成链路，可切换检索策略并输出完整轨迹。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm.advanced_rag import MODES, AdvancedRAGService
from llm.client import LLMClient
from llm.document import load_documents
from llm.pg_store import PgChunkStore
from llm.query import LLMQueryProcessor
from llm.rerank import LLMReranker
from llm.vector_store import MemoryVectorStore

ROOT = Path(__file__).resolve().parents[1]
DOCS_PATH = ROOT / "data" / "docs" / "policies.md"


def create_service(
    store_kind: str = "memory", *, mode: str = "hybrid",
    rewrite: bool = False, rerank: bool = False,
    llm_enhance: bool = False,
) -> AdvancedRAGService:
    store = MemoryVectorStore() if store_kind == "memory" else PgChunkStore()
    llm = LLMClient() if llm_enhance else None
    return AdvancedRAGService(
        store, mode=mode, rewrite=rewrite, use_rerank=rerank,
        query_processor=LLMQueryProcessor(llm) if llm_enhance else None,
        reranker=LLMReranker(llm) if llm_enhance else None,
    )


def ensure_index(service: AdvancedRAGService, docs_path: str | Path = DOCS_PATH, *, rebuild: bool = False):
    if rebuild or service.store.count() == 0:
        return service.index_documents(load_documents(docs_path), clear=rebuild)
    if service.bm25.count() == 0:
        service.load_retrieval_state()
    return None


def print_response(response) -> None:
    print(f"\n问题：{response.query}\n回答：{response.answer}")
    print(f"拒答：{response.refused}；引用状态：{response.citation_status}")
    print(f"检索轨迹：{json.dumps(response.trace, ensure_ascii=False)}")
    for citation in response.citations:
        print(f"  [{citation.index}] {citation.document_id} / {citation.chunk_id} score={citation.score:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="企业制度 Advanced RAG 问答")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--store", choices=["memory", "pg"], default="memory")
    parser.add_argument("--mode", choices=sorted(MODES), default="hybrid")
    parser.add_argument("--docs", type=Path, default=DOCS_PATH)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--llm-enhance", action="store_true", help="改写与重排使用真实 LLM")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=12)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--category")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    service = create_service(
        args.store, mode=args.mode, rewrite=args.rewrite,
        rerank=args.rerank, llm_enhance=args.llm_enhance,
    )
    service.candidate_k = args.candidate_k
    stats = ensure_index(service, args.docs, rebuild=args.rebuild)
    if stats:
        print(f"索引完成：documents={stats.documents}, chunks={stats.chunks}")
    queries = [args.query] if args.query else [
        "团队聚餐超标部分谁承担？", "密码多少天更换一次？", "会议纪要如何保存？",
    ]
    responses = [
        service.answer(query, top_k=args.top_k, min_score=args.min_score, category=args.category)
        for query in queries
    ]
    if args.json:
        print(json.dumps([response.to_dict() for response in responses], ensure_ascii=False, indent=2))
    else:
        for response in responses:
            print_response(response)
    if not args.query and not args.json:
        output = ROOT / "data" / "advanced_rag_demo.json"
        output.write_text(json.dumps([r.to_dict() for r in responses], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {output}")


if __name__ == "__main__":
    main()
