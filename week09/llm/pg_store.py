"""pgvector 知识库存储：tenant / kb / doc_key / version / classification / acl 全部落库。

权限白名单查询以 Python 侧 ``can_access`` 为准，SQL 只负责租户与 KB 的硬过滤，
避免把复杂 ACL 拼进 SQL 造成漏过滤；租户过滤同时在 SQL 与 Python 双层执行。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

load_dotenv()

DEFAULT_DSN = "postgresql://lab:lab123@localhost:5436/ai_agent_lab_knowledge_base"

FILTER_COLUMNS = {
    "tenant", "kb", "doc_key", "version", "classification", "document_id", "active",
}


@dataclass
class SearchResult:
    id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.8g}" for value in vector) + "]"


def _where(filters: dict | None) -> tuple[str, list]:
    if not filters:
        return "", []
    clauses, params = [], []
    for key, value in filters.items():
        if key not in FILTER_COLUMNS:
            raise ValueError(f"不允许按 {key} 过滤")
        clauses.append(f"{key} = %s")
        params.append(value)
    return " WHERE " + " AND ".join(clauses), params


class PgKnowledgeStore:
    def __init__(self, dsn: str | None = None, *, table: str = "kb_chunks"):
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError(f"非法表名: {table}")
        self.dsn = dsn or os.getenv("RAG_DATABASE_URL", DEFAULT_DSN)
        self.table = table

    def _connect(self):
        return psycopg.connect(self.dsn)

    def init_schema(self, sql_path: str | Path) -> None:
        with self._connect() as conn:
            conn.execute(Path(sql_path).read_text(encoding="utf-8"))

    def count(self, filters: dict | None = None) -> int:
        clause, params = _where(filters)
        with self._connect() as conn:
            return conn.execute(f"SELECT count(*) FROM {self.table}{clause}", params).fetchone()[0]

    def clear(self, filters: dict | None = None) -> int:
        clause, params = _where(filters)
        with self._connect() as conn:
            result = conn.execute(f"DELETE FROM {self.table}{clause}", params)
            return result.rowcount

    def delete_by(self, filters: dict) -> int:
        if not filters:
            raise ValueError("delete_by 必须提供过滤条件，避免误删整个知识库")
        return self.clear(filters)

    def update_metadata(self, filters: dict, patch: dict) -> int:
        if not filters:
            raise ValueError("update_metadata 必须提供过滤条件")
        clause, params = _where(filters)
        classification = patch.get("classification")
        acl = patch.get("acl")
        version = patch.get("version")
        sql = f"""
            UPDATE {self.table}
            SET metadata = metadata || %s::jsonb,
                classification = COALESCE(%s, classification),
                acl = COALESCE(%s::jsonb, acl),
                version = COALESCE(%s, version),
                updated_at = now()
            {clause}
        """
        with self._connect() as conn:
            result = conn.execute(sql, [
                Jsonb(patch), classification,
                Jsonb(acl) if acl is not None else None, version, *params,
            ])
            return result.rowcount

    def upsert_many(self, records: list[dict]) -> None:
        sql = f"""
            INSERT INTO {self.table} (
                id, tenant, kb, doc_key, version, document_id, title, category,
                source, section, classification, acl, chunk_index, text,
                embedding, metadata, active
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s::vector, %s, TRUE
            )
            ON CONFLICT (id) DO UPDATE SET
                tenant = EXCLUDED.tenant, kb = EXCLUDED.kb, doc_key = EXCLUDED.doc_key,
                version = EXCLUDED.version, document_id = EXCLUDED.document_id,
                title = EXCLUDED.title, category = EXCLUDED.category, source = EXCLUDED.source,
                section = EXCLUDED.section, classification = EXCLUDED.classification,
                acl = EXCLUDED.acl, chunk_index = EXCLUDED.chunk_index, text = EXCLUDED.text,
                embedding = EXCLUDED.embedding, metadata = EXCLUDED.metadata,
                active = TRUE, updated_at = now()
        """
        with self._connect() as conn:
            with conn.cursor() as cursor:
                for record in records:
                    metadata = record["metadata"]
                    cursor.execute(sql, (
                        record["id"], metadata["tenant"], metadata["kb"], metadata["doc_key"],
                        metadata["version"], metadata["document_id"], metadata["title"],
                        metadata["category"], metadata["source"], metadata.get("section"),
                        metadata["classification"], Jsonb(metadata.get("acl", {})),
                        metadata["chunk_index"], record["text"],
                        _vector_literal(record["vector"]), Jsonb(metadata),
                    ))

    def get(self, id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT id, text, metadata FROM {self.table} WHERE id = %s", (id,),
            ).fetchone()
        if row is None:
            return None
        return {"id": row[0], "text": row[1], "metadata": row[2]}

    def all(self, filters: dict | None = None) -> list[dict]:
        clause, params = _where(filters)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, text, metadata FROM {self.table}{clause}", params,
            ).fetchall()
        return [{"id": row[0], "text": row[1], "metadata": row[2]} for row in rows]

    def search(
        self, query_vector: list[float], *, top_k: int = 5,
        min_score: float = -1.0, filters: dict | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        clause, params = _where(filters)
        where = (clause + " AND " if clause else " WHERE ") + "embedding <=> %s::vector <= %s"
        query = _vector_literal(query_vector)
        sql = f"""
            SELECT id, text, 1 - (embedding <=> %s::vector) AS score, metadata
            FROM {self.table}{where}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        args = [query, *params, query, 1.0 - min_score, query, top_k]
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [
            SearchResult(id=row[0], text=row[1], score=float(row[2]), metadata=row[3])
            for row in rows
        ]
