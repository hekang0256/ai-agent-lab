"""文档版本登记表：记录每个逻辑文档的版本、哈希、状态与历史。

版本的对象是“一个逻辑文档”（manifest 里的 doc_key），不是单个 Chunk。
文档内容变化 → 版本 +1，旧 Chunk 删除后重新嵌入；
只有 ACL/密级变化 → 不重新嵌入，只更新元数据；
内容与配置都没变 → 跳过，这就是增量索引。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class DocumentRecord:
    doc_key: str
    tenant: str
    kb: str
    version: int
    status: str
    content_hash: str
    config_hash: str
    source: str
    title: str
    chunk_count: int
    classification: str
    acl: dict
    updated_at: str = field(default_factory=utcnow)
    history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "DocumentRecord":
        return cls(**payload)

    def history_entry(self) -> dict:
        return {
            "version": self.version, "status": self.status,
            "content_hash": self.content_hash, "config_hash": self.config_hash,
            "chunk_count": self.chunk_count, "classification": self.classification,
            "updated_at": self.updated_at,
        }


class DocumentRegistry:
    def __init__(self, records: dict[str, DocumentRecord] | None = None):
        self._records: dict[str, DocumentRecord] = records or {}

    def get(self, doc_key: str) -> DocumentRecord | None:
        return self._records.get(doc_key)

    def upsert(self, record: DocumentRecord) -> None:
        self._records[record.doc_key] = record

    def remove(self, doc_key: str) -> None:
        self._records.pop(doc_key, None)

    def all(self) -> list[DocumentRecord]:
        return list(self._records.values())

    def for_kb(self, tenant: str, kb: str) -> list[DocumentRecord]:
        return [r for r in self._records.values() if r.tenant == tenant and r.kb == kb]

    def for_tenant(self, tenant: str) -> list[DocumentRecord]:
        return [r for r in self._records.values() if r.tenant == tenant]

    def clear(self, *, tenant: str | None = None, kb: str | None = None) -> int:
        targets = [
            key for key, record in self._records.items()
            if (tenant is None or record.tenant == tenant) and (kb is None or record.kb == kb)
        ]
        for key in targets:
            del self._records[key]
        return len(targets)

    def __len__(self) -> int:
        return len(self._records)

    def to_dict(self) -> dict:
        return {"documents": {key: record.to_dict() for key, record in self._records.items()}}

    @classmethod
    def from_dict(cls, payload: dict) -> "DocumentRegistry":
        records = {
            key: DocumentRecord.from_dict(value)
            for key, value in payload.get("documents", {}).items()
        }
        return cls(records)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DocumentRegistry":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
