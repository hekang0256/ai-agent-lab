from pathlib import Path

import pytest

from llm.advanced_rag import AdvancedRAGService
from llm.document import load_documents
from llm.embedding import MockEmbeddingClient
from llm.mock import MockLLMClient
from llm.parent_child import assemble_parents, build_parent_child
from llm.vector_store import MemoryVectorStore, SearchResult

ROOT = Path(__file__).resolve().parents[1]


def long_documents():
    return load_documents(ROOT / "data" / "docs" / "long_policy.md")


def test_parent_child_ids_and_metadata():
    index = build_parent_child(long_documents(), parent_size=240, child_size=70, child_overlap=10)
    assert len(index.children) > len(index.parents) > 3
    assert all(child.metadata["parent_id"] in index.parents for child in index.children)
    assert all(child.metadata["parent_text"] for child in index.children)
    assert len({child.id for child in index.children}) == len(index.children)


def test_parent_assembly_deduplicates():
    index = build_parent_child(long_documents()[:1], parent_size=240, child_size=70, child_overlap=10)
    first, second = index.children[:2]
    assert first.metadata["parent_id"] == second.metadata["parent_id"]
    children = [
        SearchResult(first.id, first.text, 0.9, first.metadata),
        SearchResult(second.id, second.text, 0.8, second.metadata),
    ]
    parents = assemble_parents(children, index.parents, top_k=3)
    assert len(parents) == 1
    assert len(parents[0].metadata["matched_child_ids"]) == 2
    assert parents[0].text == first.metadata["parent_text"]


def test_parent_child_service_returns_parent_context(llm_client):
    service = AdvancedRAGService(
        MemoryVectorStore(), embedding_client=MockEmbeddingClient(),
        llm_client=llm_client, mode="parent_child",
        parent_size=240, child_size=70, child_overlap=10,
    )
    service.index_documents(long_documents())
    results = service.retrieve("连续三天以上的年假由谁审批", top_k=2)
    assert results
    assert ":parent:" in results[0].id
    assert results[0].metadata["retrieval_granularity"] == "parent"
    assert results[0].metadata["matched_child_ids"]


def test_invalid_parent_child_sizes():
    with pytest.raises(ValueError):
        build_parent_child(long_documents()[:1], parent_size=50, child_size=100)
