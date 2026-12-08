"""审计日志：记录每一次知识库问答的“谁、问什么、看到了哪些 Chunk、为什么拒答”。

注意：审计只记录“返回给该用户的” Chunk 与引用，不记录被拒绝文档的正文，
避免日志本身变成越权泄露渠道。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class AuditEntry:
    request_id: str
    tenant: str
    user_id: str
    department: str
    roles: list[str]
    kb: str | None
    query: str
    candidate_count: int
    authorized_count: int
    denied_count: int
    returned_chunk_ids: list[str]
    cited_doc_keys: list[str]
    refused: bool
    refusal_reason: str | None
    latency_ms: float = 0.0
    model: str = ""
    timestamp: str = field(default_factory=_now)

    def to_dict(self) -> dict:
        return asdict(self)


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[AuditEntry] = []

    def record(self, entry: AuditEntry) -> None:
        self.entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def to_list(self) -> list[dict]:
        return [entry.to_dict() for entry in self.entries]
