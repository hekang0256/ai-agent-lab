"""实验 9-C：版本、增量索引、删除与重建。

在一个临时知识库里依次演示：
新增 → 无变化跳过 → 内容更新出新版本 → 仅 ACL 变化不重新嵌入
→ 删除 → 重新新增 → prune 清理 → rebuild 重建。
结果写入 data/versioning_demo.json。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from llm.embedding import MockEmbeddingClient
from llm.ingest import IngestionPipeline
from llm.manifest import ManifestEntry
from llm.registry import DocumentRegistry
from llm.vector_store import MemoryKnowledgeStore

ROOT = Path(__file__).resolve().parents[1]
TENANT = "demo"
KB = "policies"
DOC_KEY = "demo/policies/travel"


def _snapshot(label: str, report, store, registry) -> dict:
    record = registry.get(DOC_KEY)
    chunks = store.all(filters={"doc_key": DOC_KEY})
    return {
        "step": label,
        "actions": report.counts,
        "action_detail": [
            {key: action.get(key) for key in ("action", "version", "chunk_count", "previous_version")}
            | {"doc_key": action["doc_key"]}
            for action in report.actions
        ],
        "registry": None if record is None else {
            "status": record.status, "version": record.version,
            "chunk_count": record.chunk_count, "classification": record.classification,
            "history_len": len(record.history),
        },
        "store_count": store.count(filters={"doc_key": DOC_KEY}),
        "chunk_ids": sorted(chunk["id"] for chunk in chunks),
        "chunk_classification": sorted({chunk["metadata"]["classification"] for chunk in chunks}),
    }


def main() -> None:
    steps = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "travel.md"
        path.write_text("# 差旅制度\n\n员工出差需提前申请，住宿每晚不超过600元。", encoding="utf-8")
        entry = ManifestEntry(
            path=path, tenant=TENANT, kb=KB, doc_key=DOC_KEY, title="差旅制度",
            classification="internal", owner_department="finance",
        )
        store = MemoryKnowledgeStore()
        registry = DocumentRegistry()
        pipeline = IngestionPipeline(store, registry, embedding_client=MockEmbeddingClient(dim=256))

        steps.append(_snapshot("1. 首次入库", pipeline.ingest([entry]), store, registry))
        steps.append(_snapshot("2. 内容未变", pipeline.ingest([entry]), store, registry))

        path.write_text("# 差旅制度\n\n员工出差需提前申请，住宿每晚不超过500元，并需提供发票。", encoding="utf-8")
        steps.append(_snapshot("3. 正文更新", pipeline.ingest([entry]), store, registry))

        entry.classification = "confidential"
        entry.allowed_departments = ["finance"]
        steps.append(_snapshot("4. 仅 ACL 变化", pipeline.ingest([entry]), store, registry))

        pipeline.delete(DOC_KEY)
        steps.append(_snapshot("5. 软删除", _EmptyReport(), store, registry))

        steps.append(_snapshot("6. 删除后重新入库", pipeline.ingest([entry]), store, registry))
        steps.append(_snapshot("7. prune 移除清单外文档", pipeline.ingest([], tenant=TENANT, kb=KB, prune=True), store, registry))
        steps.append(_snapshot("8. 全量重建", pipeline.rebuild([entry], tenant=TENANT, kb=KB), store, registry))

    for step in steps:
        print(f"{step['step']:28s} actions={step['actions']} registry={step['registry']} store={step['store_count']}")
    (ROOT / "data" / "versioning_demo.json").write_text(
        json.dumps(steps, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("\n已写入 data/versioning_demo.json")


class _EmptyReport:
    def __init__(self) -> None:
        self.actions = []
        self.embedding_tokens = 0
        self.pruned = 0

    @property
    def counts(self) -> dict:
        return {}

    @property
    def chunks_written(self) -> int:
        return 0


if __name__ == "__main__":
    main()
