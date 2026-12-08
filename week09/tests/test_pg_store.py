"""真实 pgvector 集成测试；独立测试表，Docker 不可用时跳过。"""
import pytest

from llm.pg_store import PgKnowledgeStore

TEST_TABLE = "kb_chunks_test"


@pytest.fixture()
def pg_store():
    store = PgKnowledgeStore(table=TEST_TABLE)
    try:
        with store._connect() as conn:
            conn.execute(f"DROP TABLE IF EXISTS {TEST_TABLE}")
            conn.execute(f"CREATE TABLE {TEST_TABLE} (LIKE kb_chunks INCLUDING ALL)")
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid='kb_chunks'::regclass AND attname='embedding'"
            ).fetchone()
            dim = int(row[0]) if row and row[0] > 0 else 1024
    except Exception as error:
        pytest.skip(f"pgvector 不可用：{error}（请先 docker compose up -d）")
    store._dim = dim
    yield store
    with store._connect() as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TEST_TABLE}")


def _record(store, doc_key, tenant, kb, classification, vector_value):
    return {
        "id": f"{doc_key}#00:chunk:000", "text": f"{doc_key} 正文",
        "vector": [vector_value] * store._dim,
        "metadata": {
            "tenant": tenant, "kb": kb, "doc_key": doc_key, "version": 1,
            "document_id": f"{doc_key}#00", "title": doc_key, "category": "制度",
            "source": "test", "section": "制度", "chunk_index": 0,
            "classification": classification,
            "acl": {"classification": classification, "allowed_departments": []},
        },
    }


def test_pg_tenant_filter_and_delete(pg_store):
    pg_store.upsert_many([
        _record(pg_store, "acme/policies/a", "acme", "policies", "internal", 0.1),
        _record(pg_store, "globex/policies/b", "globex", "policies", "internal", 0.2),
    ])
    assert pg_store.count() == 2
    assert pg_store.count(filters={"tenant": "acme"}) == 1
    results = pg_store.search([0.1] * pg_store._dim, top_k=5, min_score=-1.0, filters={"tenant": "acme"})
    assert [result.metadata["doc_key"] for result in results] == ["acme/policies/a"]
    assert pg_store.delete_by({"doc_key": "acme/policies/a"}) == 1
    assert pg_store.count(filters={"tenant": "acme"}) == 0


def test_pg_update_metadata(pg_store):
    pg_store.upsert_many([_record(pg_store, "acme/policies/c", "acme", "policies", "internal", 0.3)])
    updated = pg_store.update_metadata(
        {"doc_key": "acme/policies/c"},
        {"classification": "confidential", "acl": {"classification": "confidential", "allowed_departments": ["hr"]}},
    )
    assert updated == 1
    record = pg_store.get("acme/policies/c#00:chunk:000")
    assert record["metadata"]["classification"] == "confidential"
    assert record["metadata"]["acl"]["allowed_departments"] == ["hr"]


def test_pg_rejects_unsafe_filter_and_table(pg_store):
    with pytest.raises(ValueError):
        pg_store.count(filters={"text": "x"})
    with pytest.raises(ValueError):
        PgKnowledgeStore(table="bad;DROP TABLE kb_chunks")
