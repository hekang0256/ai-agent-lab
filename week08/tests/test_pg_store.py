"""真实 pgvector 集成测试；独立测试表，Docker 不可用时跳过。"""
import pytest

from llm.advanced_rag import AdvancedRAGService
from llm.document import SourceDocument
from llm.embedding import MockEmbeddingClient
from llm.pg_store import PgChunkStore


@pytest.fixture()
def pg_store():
    store = PgChunkStore(table="advanced_rag_chunks_test")
    try:
        with store._connect() as conn:
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid='advanced_rag_chunks'::regclass AND attname='embedding'"
            ).fetchone()
            dim = int(row[0]) if row and row[0] > 0 else 1024
            conn.execute("DROP TABLE IF EXISTS advanced_rag_chunks_test")
            conn.execute(f"""
                CREATE TABLE advanced_rag_chunks_test (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
                    title TEXT NOT NULL, category TEXT NOT NULL,
                    source TEXT NOT NULL, chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL, embedding vector({dim}) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
            """)
    except Exception as error:
        pytest.skip(f"pgvector 不可用：{error}（请先 docker compose up -d）")
    yield store
    with store._connect() as conn:
        conn.execute("DROP TABLE IF EXISTS advanced_rag_chunks_test")


def _dim(store):
    with store._connect() as conn:
        return conn.execute(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid=to_regclass(%s) AND attname='embedding'",
            (store.table,),
        ).fetchone()[0]


def test_pg_hybrid_round_trip(pg_store):
    service = AdvancedRAGService(
        pg_store, embedding_client=MockEmbeddingClient(dim=_dim(pg_store)), mode="hybrid",
    )
    service.index_documents([
        SourceDocument("D1", "差旅制度", "出差打车费用凭发票报销。", category="财务"),
        SourceDocument("D2", "VPN 制度", "远程访问内网必须使用 VPN。", category="IT"),
    ])
    results = service.retrieve("打车怎么报销", top_k=1)
    assert results[0].metadata["document_id"] == "D1"
    assert pg_store.count() == 2


def test_pg_jsonb_parent_metadata_and_reload(pg_store):
    metadata = {
        "document_id": "D1", "title": "长文档", "category": "人事", "source": "long.md",
        "chunk_index": 0, "parent_id": "D1:parent:000", "parent_text": "完整父文档",
    }
    pg_store.upsert_many([{"id": "D1:child:000", "text": "子块", "vector": [0.1] * _dim(pg_store), "metadata": metadata}])
    record = pg_store.all()[0]
    assert record["metadata"]["parent_text"] == "完整父文档"
    service = AdvancedRAGService(pg_store, embedding_client=MockEmbeddingClient(dim=_dim(pg_store)))
    service.load_retrieval_state()
    assert service.bm25.count() == 1


def test_invalid_table_name():
    with pytest.raises(ValueError):
        PgChunkStore(table="bad;DROP TABLE advanced_rag_chunks")
