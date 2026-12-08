"""内存知识库：与 PgKnowledgeStore 同接口，供离线实验和测试。

所有 Chunk 元数据都带 tenant / kb / doc_key / version / classification / acl，
删除与更新按这些维度过滤，模拟真实知识库的增量维护。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .similarity import cosine_similarity


@dataclass
class SearchResult:
    id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


@dataclass
class VectorRecord:
    id: str
    text: str
    vector: list[float]
    metadata: dict = field(default_factory=dict)


def _matches(metadata: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    return all(metadata.get(key) == value for key, value in filters.items())


class MemoryKnowledgeStore:
    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    def count(self, filters: dict | None = None) -> int:
        return sum(1 for record in self._records.values() if _matches(record.metadata, filters))

    def clear(self, filters: dict | None = None) -> int:
        if filters is None:
            removed = len(self._records)
            self._records.clear()
            return removed
        targets = [key for key, record in self._records.items() if _matches(record.metadata, filters)]
        for key in targets:
            del self._records[key]
        return len(targets)

    def upsert_many(self, records: list[dict]) -> None:
        for record in records:
            vector = record["vector"]
            if self._records and len(vector) != len(next(iter(self._records.values())).vector):
                raise ValueError("向量维度与已有索引不一致")
            self._records[record["id"]] = VectorRecord(
                id=record["id"], text=record["text"], vector=list(vector),
                metadata=dict(record.get("metadata", {})),
            )

    def get(self, id: str) -> VectorRecord | None:
        return self._records.get(id)

    def all(self, filters: dict | None = None) -> list[dict]:
        return [
            {
                "id": record.id, "text": record.text, "vector": list(record.vector),
                "metadata": dict(record.metadata),
            }
            for record in self._records.values()
            if _matches(record.metadata, filters)
        ]

    def delete_by(self, filters: dict) -> int:
        if not filters:
            raise ValueError("delete_by 必须提供过滤条件，避免误删整个知识库")
        return self.clear(filters)

    def update_metadata(self, filters: dict, patch: dict) -> int:
        if not filters:
            raise ValueError("update_metadata 必须提供过滤条件")
        updated = 0
        for record in self._records.values():
            if _matches(record.metadata, filters):
                record.metadata.update(patch)
                updated += 1
        return updated

    def search(
        self, query_vector: list[float], *, top_k: int = 5,
        min_score: float = -1.0, filters: dict | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        results = []
        for record in self._records.values():
            if not _matches(record.metadata, filters):
                continue
            score = cosine_similarity(query_vector, record.vector)
            if score >= min_score:
                results.append(SearchResult(record.id, record.text, score, dict(record.metadata)))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]
