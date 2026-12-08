"""入库流水线：解析 → 清洗 → 分块 → 嵌入 → 写入 → 版本登记。

增量索引判断（以 doc_key 为单位）：
- content_hash 变化（正文或标题/section 变化影响嵌入）→ 新版本，删旧 Chunk 重新嵌入
- 仅 config_hash 变化（密级/ACL/类目）→ 只更新元数据，不重新嵌入
- 两者都没变 → unchanged，跳过
- 清单中已删除的文档（prune=True）→ 删除索引并软删除登记
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .acl import DocumentACL
from .chunking import chunk_documents
from .document import SourceDocument, parse_document
from .embedding import get_embedding_client
from .manifest import ManifestEntry
from .ocr import OCRBackend
from .registry import DocumentRecord, DocumentRegistry, utcnow


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class IngestReport:
    actions: list[dict] = field(default_factory=list)
    embedding_tokens: int = 0
    pruned: int = 0

    @property
    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for action in self.actions:
            counts[action["action"]] = counts.get(action["action"], 0) + 1
        return counts

    @property
    def chunks_written(self) -> int:
        return sum(action.get("chunk_count", 0) for action in self.actions if action["action"] in {"added", "updated"})

    def to_dict(self) -> dict:
        return {
            "counts": self.counts, "chunks_written": self.chunks_written,
            "embedding_tokens": self.embedding_tokens, "pruned": self.pruned,
            "actions": self.actions,
        }


class IngestionPipeline:
    def __init__(
        self, store, registry: DocumentRegistry, *, embedding_client=None,
        chunk_size: int = 220, overlap: int = 40, chunk_strategy: str = "sentence",
        ocr_backend: OCRBackend | None = None,
    ):
        self.store = store
        self.registry = registry
        self.embedding_client = embedding_client or get_embedding_client()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunk_strategy = chunk_strategy
        self.ocr_backend = ocr_backend

    def _prepare_documents(self, entry: ManifestEntry) -> list[SourceDocument]:
        parsed = parse_document(entry.path, ocr_backend=self.ocr_backend)
        prepared = []
        for index, document in enumerate(parsed):
            title = entry.title if len(parsed) == 1 else f"{entry.title} · {document.title}"
            metadata = {
                **document.metadata,
                "tenant": entry.tenant, "kb": entry.kb, "doc_key": entry.doc_key,
                "owner_department": entry.owner_department,
            }
            prepared.append(SourceDocument(
                id=f"{entry.doc_key}#{index:02d}", title=title, text=document.text,
                category=entry.category, source=str(entry.path),
                section=document.section or entry.title, metadata=metadata,
            ))
        return prepared

    @staticmethod
    def _content_hash(documents: list[SourceDocument]) -> str:
        payload = "\n\n".join(f"{document.section or document.title}\n{document.text}" for document in documents)
        return _sha256(payload)

    @staticmethod
    def _config_hash(entry: ManifestEntry, acl: DocumentACL) -> str:
        payload = json.dumps(
            {
                "category": entry.category,
                "acl": acl.to_dict(),
            },
            ensure_ascii=False, sort_keys=True,
        )
        return _sha256(payload)

    def _write_chunks(self, entry: ManifestEntry, documents: list[SourceDocument], acl: DocumentACL, version: int):
        chunks = chunk_documents(
            documents, chunk_size=self.chunk_size, overlap=self.overlap,
            strategy=self.chunk_strategy,
        )
        if not chunks:
            raise ValueError(f"{entry.doc_key} 没有生成任何 Chunk")
        embedding_response = self.embedding_client.embed([chunk.embedding_text for chunk in chunks])
        if len(embedding_response.embeddings) != len(chunks):
            raise ValueError("Embedding 返回数量与 Chunk 数量不一致")
        records = []
        for chunk, vector in zip(chunks, embedding_response.embeddings):
            metadata = {
                **chunk.metadata,
                "tenant": entry.tenant, "kb": entry.kb, "doc_key": entry.doc_key,
                "version": version, "document_id": chunk.document_id,
                "title": chunk.title, "category": chunk.category, "source": chunk.source,
                "section": chunk.section, "chunk_index": chunk.chunk_index,
                "classification": acl.classification, "acl": acl.to_dict(),
            }
            records.append({
                "id": chunk.id, "text": chunk.text, "vector": vector, "metadata": metadata,
            })
        self.store.delete_by({"doc_key": entry.doc_key})
        self.store.upsert_many(records)
        return len(records), embedding_response.total_tokens

    def ingest(
        self, entries: list[ManifestEntry], *, tenant: str | None = None,
        kb: str | None = None, prune: bool = False, raise_on_error: bool = False,
    ) -> IngestReport:
        scoped = [
            entry for entry in entries
            if (tenant is None or entry.tenant == tenant) and (kb is None or entry.kb == kb)
        ]
        report = IngestReport()
        for entry in scoped:
            try:
                report.actions.append(self._ingest_one(entry, report))
            except Exception as error:
                if raise_on_error:
                    raise
                report.actions.append({
                    "doc_key": entry.doc_key, "action": "error",
                    "error": f"{type(error).__name__}: {error}", "chunk_count": 0,
                })
        if prune:
            report.pruned = self._prune(scoped, tenant=tenant, kb=kb)
        return report

    def _ingest_one(self, entry: ManifestEntry, report: IngestReport) -> dict:
        documents = self._prepare_documents(entry)
        content_hash = self._content_hash(documents)
        config_hash = self._config_hash(entry, entry.acl)
        record = self.registry.get(entry.doc_key)
        common = {
            "doc_key": entry.doc_key, "tenant": entry.tenant, "kb": entry.kb,
            "content_hash": content_hash, "config_hash": config_hash,
            "source": str(entry.path), "title": entry.title,
            "classification": entry.classification, "acl": entry.acl.to_dict(),
        }

        if record is None or record.status == "deleted":
            version = (record.version + 1) if record is not None else 1
            chunk_count, tokens = self._write_chunks(entry, documents, entry.acl, version)
            new_record = DocumentRecord(
                version=version, status="active", chunk_count=chunk_count, **common,
            )
            new_record.history = list(record.history) if record else []
            new_record.history.append(new_record.history_entry())
            self.registry.upsert(new_record)
            report.embedding_tokens += tokens
            return {**common, "action": "added", "version": version, "chunk_count": chunk_count}

        if record.content_hash != content_hash:
            version = record.version + 1
            chunk_count, tokens = self._write_chunks(entry, documents, entry.acl, version)
            new_record = DocumentRecord(
                version=version, status="active", chunk_count=chunk_count, **common,
            )
            new_record.history = list(record.history)
            new_record.history.append(new_record.history_entry())
            self.registry.upsert(new_record)
            report.embedding_tokens += tokens
            return {
                **common, "action": "updated", "version": version,
                "previous_version": record.version, "chunk_count": chunk_count,
            }

        if record.config_hash != config_hash:
            self.store.update_metadata(
                {"doc_key": entry.doc_key},
                {
                    "classification": entry.classification, "acl": entry.acl.to_dict(),
                    "category": entry.category, "version": record.version,
                },
            )
            record.config_hash = config_hash
            record.classification = entry.classification
            record.acl = entry.acl.to_dict()
            record.updated_at = utcnow()
            record.history.append(record.history_entry())
            self.registry.upsert(record)
            return {
                **common, "action": "acl_updated", "version": record.version,
                "chunk_count": record.chunk_count,
            }

        return {**common, "action": "unchanged", "version": record.version, "chunk_count": record.chunk_count}

    def _prune(self, scoped: list[ManifestEntry], *, tenant: str | None, kb: str | None) -> int:
        manifest_keys = {entry.doc_key for entry in scoped}
        removed = 0
        for record in list(self.registry.all()):
            if record.status != "active" or record.doc_key in manifest_keys:
                continue
            if tenant is not None and record.tenant != tenant:
                continue
            if kb is not None and record.kb != kb:
                continue
            self.delete(record.doc_key)
            removed += 1
        return removed

    def delete(self, doc_key: str, *, hard: bool = False) -> bool:
        record = self.registry.get(doc_key)
        if record is None:
            return False
        self.store.delete_by({"doc_key": doc_key})
        if hard:
            self.registry.remove(doc_key)
        else:
            record.status = "deleted"
            record.chunk_count = 0
            record.updated_at = utcnow()
            record.history.append(record.history_entry())
            self.registry.upsert(record)
        return True

    def rebuild(self, entries: list[ManifestEntry], *, tenant: str | None = None, kb: str | None = None) -> IngestReport:
        filters = {}
        if tenant is not None:
            filters["tenant"] = tenant
        if kb is not None:
            filters["kb"] = kb
        if filters:
            self.store.delete_by(filters)
        else:
            self.store.clear()
        self.registry.clear(tenant=tenant, kb=kb)
        return self.ingest(entries, tenant=tenant, kb=kb)


def manifest_stats(entries: list[ManifestEntry]) -> dict:
    stats: dict = {"documents": len(entries), "by_tenant": {}, "by_kb": {}, "by_classification": {}}
    for entry in entries:
        stats["by_tenant"][entry.tenant] = stats["by_tenant"].get(entry.tenant, 0) + 1
        key = f"{entry.tenant}/{entry.kb}"
        stats["by_kb"][key] = stats["by_kb"].get(key, 0) + 1
        stats["by_classification"][entry.classification] = stats["by_classification"].get(entry.classification, 0) + 1
    return stats
