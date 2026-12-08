"""企业知识库 CLI：入库、重建、按用户提问、检索、版本列表、删除与审计。

默认使用离线 Mock（LLM 与 Embedding），加 --real 才调用真实模型。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm.audit import AuditLog
from llm.client import get_client
from llm.embedding import MockEmbeddingClient, get_embedding_client
from llm.ingest import IngestionPipeline, manifest_stats
from llm.manifest import ManifestEntry, load_manifest
from llm.mock import MockLLMClient
from llm.org import Organization, load_organization
from llm.pg_store import PgKnowledgeStore
from llm.rag import EnterpriseKnowledgeBase
from llm.registry import DocumentRegistry
from llm.vector_store import MemoryKnowledgeStore

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifest.json"
ORG_PATH = ROOT / "data" / "org.json"
REGISTRY_PATH = ROOT / "data" / "registry.json"
AUDIT_PATH = ROOT / "data" / "audit.jsonl"
SCHEMA_PATH = ROOT / "db" / "init.sql"


@dataclass
class Stack:
    store: Any
    pipeline: IngestionPipeline
    kb: EnterpriseKnowledgeBase
    org: Organization
    entries: list[ManifestEntry]
    registry_path: Path | None = None

    def ingest(self, *, tenant=None, kb=None, rebuild=False, prune=False):
        if rebuild:
            report = self.pipeline.rebuild(self.entries, tenant=tenant, kb=kb)
        else:
            report = self.pipeline.ingest(self.entries, tenant=tenant, kb=kb, prune=prune)
        self.save_registry()
        return report

    def save_registry(self) -> None:
        if self.registry_path is not None:
            self.pipeline.registry.save(self.registry_path)


def create_stack(
    store_kind: str = "memory", *, use_mock: bool = True,
    chunk_strategy: str = "sentence", chunk_size: int = 220, overlap: int = 40,
    persist: bool = False,
) -> Stack:
    embedding_dim = 1024 if store_kind == "pg" else 256
    if use_mock:
        embedding_client = MockEmbeddingClient(dim=embedding_dim)
        llm_client = MockLLMClient()
    else:
        embedding_client = get_embedding_client()
        llm_client = get_client()

    if store_kind == "memory":
        store = MemoryKnowledgeStore()
        registry_path = None
        audit_path = AUDIT_PATH if persist else None
    elif store_kind == "pg":
        store = PgKnowledgeStore()
        store.init_schema(SCHEMA_PATH)
        registry_path = REGISTRY_PATH if persist else None
        audit_path = AUDIT_PATH if persist else None
    else:
        raise ValueError(f"未知 store: {store_kind}")

    registry = DocumentRegistry.load(registry_path) if registry_path else DocumentRegistry()
    pipeline = IngestionPipeline(
        store, registry, embedding_client=embedding_client,
        chunk_size=chunk_size, overlap=overlap, chunk_strategy=chunk_strategy,
    )
    kb = EnterpriseKnowledgeBase(
        store, embedding_client=embedding_client, llm_client=llm_client,
        audit_log=AuditLog(audit_path),
    )
    return Stack(
        store=store, pipeline=pipeline, kb=kb,
        org=load_organization(ORG_PATH), entries=load_manifest(MANIFEST_PATH, base_dir=ROOT),
        registry_path=registry_path,
    )


def print_report(report) -> None:
    print(f"入库结果：{json.dumps(report.counts, ensure_ascii=False)}；"
          f"写入 Chunk={report.chunks_written}；Embedding Tokens={report.embedding_tokens}；"
          f"清理={report.pruned}")
    for action in report.actions:
        detail = action.get("error") or (
            f"v{action.get('version')} chunks={action.get('chunk_count')}"
        )
        print(f"  {action['action']:12s} {action['doc_key']:40s} {detail}")


def print_answer(answer) -> None:
    print(f"\n用户：{answer.user_id}｜租户：{answer.tenant}｜KB：{answer.kb}")
    print(f"问题：{answer.query}")
    print(f"回答：{answer.answer}")
    print(f"拒答：{answer.refused}（{answer.refusal_reason}）｜引用状态：{answer.citation_status}")
    print(f"检索轨迹：{json.dumps(answer.trace, ensure_ascii=False)}")
    for citation in answer.citations:
        print(f"  [{citation.index}] {citation.doc_key} v{citation.version} "
              f"({citation.classification}) chunk={citation.chunk_id} score={citation.score:.4f}")
    print(f"审计 ID：{answer.audit_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="企业知识库工程 CLI")
    parser.add_argument("--store", choices=["memory", "pg"], default="memory")
    parser.add_argument("--real", action="store_true", help="使用真实 LLM/Embedding")
    parser.add_argument("--persist", action="store_true", help="pg 模式下持久化 registry 与审计日志")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="显示语料清单统计")
    ingest_parser = sub.add_parser("ingest", help="增量入库")
    ingest_parser.add_argument("--tenant")
    ingest_parser.add_argument("--kb")
    ingest_parser.add_argument("--rebuild", action="store_true")
    ingest_parser.add_argument("--prune", action="store_true")

    ask_parser = sub.add_parser("ask", help="以某个用户身份提问")
    ask_parser.add_argument("user_id")
    ask_parser.add_argument("query")
    ask_parser.add_argument("--kb")
    ask_parser.add_argument("--top-k", type=int, default=3)

    search_parser = sub.add_parser("search", help="以某个用户身份检索（不生成）")
    search_parser.add_argument("user_id")
    search_parser.add_argument("query")
    search_parser.add_argument("--kb")
    search_parser.add_argument("--top-k", type=int, default=5)

    list_parser = sub.add_parser("list-docs", help="列出文档登记与版本")
    list_parser.add_argument("--tenant")
    list_parser.add_argument("--kb")

    delete_parser = sub.add_parser("delete", help="删除一个逻辑文档")
    delete_parser.add_argument("doc_key")
    delete_parser.add_argument("--hard", action="store_true")

    sub.add_parser("audit", help="查看本次进程内的审计日志")

    args = parser.parse_args()
    if args.command == "stats":
        print(json.dumps(manifest_stats(load_manifest(MANIFEST_PATH, base_dir=ROOT)), ensure_ascii=False, indent=2))
        return

    stack = create_stack(args.store, use_mock=not args.real, persist=args.persist)
    if args.command == "ingest":
        report = stack.ingest(tenant=args.tenant, kb=args.kb, rebuild=args.rebuild, prune=args.prune)
        print_report(report)
    elif args.command == "ask":
        if stack.store.count(filters={"tenant": stack.org.user(args.user_id).tenant}) == 0:
            stack.ingest()
        answer = stack.kb.answer(stack.org.user(args.user_id), args.query, kb=args.kb, top_k=args.top_k)
        print_answer(answer)
    elif args.command == "search":
        if stack.store.count() == 0:
            stack.ingest()
        retrieval = stack.kb.retrieve(stack.org.user(args.user_id), args.query, kb=args.kb, top_k=args.top_k)
        print(json.dumps(retrieval.trace, ensure_ascii=False, indent=2))
        for result in retrieval.results:
            print(f"  {result.metadata['doc_key']} v{result.metadata['version']} "
                  f"({result.metadata['classification']}) score={result.score:.4f}")
    elif args.command == "list-docs":
        if stack.store.count() == 0:
            stack.ingest()
        rows = stack.pipeline.registry.all()
        if args.tenant:
            rows = [row for row in rows if row.tenant == args.tenant]
        if args.kb:
            rows = [row for row in rows if row.kb == args.kb]
        for row in rows:
            print(f"{row.status:8s} {row.doc_key:40s} v{row.version} "
                  f"chunks={row.chunk_count} {row.classification}")
    elif args.command == "delete":
        removed = stack.pipeline.delete(args.doc_key, hard=args.hard)
        stack.save_registry()
        print(f"删除 {args.doc_key}: {removed}")
    elif args.command == "audit":
        print(json.dumps(stack.kb.audit.to_list(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
