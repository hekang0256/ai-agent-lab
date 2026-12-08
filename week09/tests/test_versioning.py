from llm.embedding import MockEmbeddingClient
from llm.ingest import IngestionPipeline
from llm.manifest import ManifestEntry
from llm.registry import DocumentRegistry
from llm.vector_store import MemoryKnowledgeStore

TENANT = "demo"
KB = "policies"
DOC_KEY = "demo/policies/travel"


def _pipeline():
    store = MemoryKnowledgeStore()
    registry = DocumentRegistry()
    pipeline = IngestionPipeline(store, registry, embedding_client=MockEmbeddingClient(dim=256))
    return store, registry, pipeline


def _entry(path, **overrides):
    values = dict(
        path=path, tenant=TENANT, kb=KB, doc_key=DOC_KEY, title="差旅制度",
        classification="internal", owner_department="finance",
    )
    values.update(overrides)
    return ManifestEntry(**values)


def test_incremental_version_lifecycle(tmp_path):
    path = tmp_path / "travel.md"
    path.write_text("# 差旅制度\n\n住宿每晚不超过600元。", encoding="utf-8")
    store, registry, pipeline = _pipeline()
    entry = _entry(path)

    first = pipeline.ingest([entry])
    assert first.counts == {"added": 1}
    record = registry.get(DOC_KEY)
    assert record.version == 1 and record.status == "active"
    original_text = store.all(filters={"doc_key": DOC_KEY})[0]["text"]

    again = pipeline.ingest([entry])
    assert again.counts == {"unchanged": 1}
    assert registry.get(DOC_KEY).version == 1

    path.write_text("# 差旅制度\n\n住宿每晚不超过500元，并需提供发票。", encoding="utf-8")
    updated = pipeline.ingest([entry])
    assert updated.counts == {"updated": 1}
    record = registry.get(DOC_KEY)
    assert record.version == 2 and len(record.history) == 2
    new_text = store.all(filters={"doc_key": DOC_KEY})[0]["text"]
    assert new_text != original_text and "500元" in new_text
    assert store.count(filters={"doc_key": DOC_KEY}) == 1

    entry.classification = "confidential"
    entry.allowed_departments = ["finance"]
    acl_only = pipeline.ingest([entry])
    assert acl_only.counts == {"acl_updated": 1}
    record = registry.get(DOC_KEY)
    assert record.version == 2
    chunk = store.all(filters={"doc_key": DOC_KEY})[0]
    assert chunk["metadata"]["classification"] == "confidential"
    assert chunk["metadata"]["acl"]["allowed_departments"] == ["finance"]


def test_delete_readd_prune_and_rebuild(tmp_path):
    path = tmp_path / "travel.md"
    path.write_text("# 差旅制度\n\n住宿每晚不超过600元。", encoding="utf-8")
    store, registry, pipeline = _pipeline()
    entry = _entry(path)
    pipeline.ingest([entry])

    assert pipeline.delete(DOC_KEY) is True
    assert registry.get(DOC_KEY).status == "deleted"
    assert registry.get(DOC_KEY).chunk_count == 0
    assert store.count(filters={"doc_key": DOC_KEY}) == 0

    readd = pipeline.ingest([entry])
    assert readd.counts == {"added": 1}
    assert registry.get(DOC_KEY).version == 2

    pruned = pipeline.ingest([], tenant=TENANT, kb=KB, prune=True)
    assert pruned.pruned == 1
    assert registry.get(DOC_KEY).status == "deleted"
    assert store.count(filters={"doc_key": DOC_KEY}) == 0

    rebuilt = pipeline.rebuild([entry], tenant=TENANT, kb=KB)
    assert rebuilt.counts == {"added": 1}
    record = registry.get(DOC_KEY)
    assert record.version == 1 and record.status == "active"
    assert store.count(filters={"doc_key": DOC_KEY}) == 1


def test_delete_unknown_document_returns_false():
    _, _, pipeline = _pipeline()
    assert pipeline.delete("missing/doc") is False


def test_delete_by_requires_filters():
    store = MemoryKnowledgeStore()
    store.upsert_many([{"id": "a", "text": "x", "vector": [1.0], "metadata": {"doc_key": "d"}}])
    try:
        store.delete_by({})
    except ValueError as error:
        assert "过滤条件" in str(error)
    else:
        raise AssertionError("delete_by({}) 必须拒绝删除整个知识库")
