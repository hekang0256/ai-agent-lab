import pytest

from llm.retrieval import BM25Index, reciprocal_rank_fusion, tokenize
from llm.vector_store import SearchResult


def records():
    return [
        {"id": "A", "text": "密码每九十天更换一次，离职关闭权限。", "metadata": {"document_id": "A", "title": "账号管理", "category": "IT"}},
        {"id": "B", "text": "会议室提前预约，纪要归档保存。", "metadata": {"document_id": "B", "title": "会议管理", "category": "行政"}},
        {"id": "C", "text": "工资每月十日发放。", "metadata": {"document_id": "C", "title": "薪酬", "category": "人事"}},
    ]


def test_tokenize_chinese_and_english():
    tokens = tokenize("VPN 与密码90天")
    assert "vpn" in tokens
    assert "90" in tokens
    assert "密码" in tokens


def test_bm25_exact_hit_and_zero_hit_excluded():
    index = BM25Index()
    index.upsert_many(records())
    results = index.search("会议纪要 归档")
    assert results[0].id == "B"
    assert all(result.score > 0 for result in results)
    assert index.search("今天中午吃什么") == []


def test_bm25_metadata_filter_and_upsert():
    index = BM25Index()
    index.upsert_many(records())
    assert all(r.metadata["category"] == "IT" for r in index.search("密码", category="IT"))
    index.upsert_many([{"id": "A", "text": "新内容只介绍邮箱", "metadata": {"title": "更新", "category": "IT"}}])
    assert index.count() == 3
    assert index.search("密码") == []


def test_invalid_bm25_and_topk_parameters():
    with pytest.raises(ValueError):
        BM25Index(k1=0)
    index = BM25Index()
    index.upsert_many(records())
    with pytest.raises(ValueError):
        index.search("密码", top_k=0)


def test_bm25_rejects_generic_partial_coverage():
    index = BM25Index()
    index.upsert_many([
        {"id": "A", "text": "公司员工应遵守本制度。", "metadata": {"title": "总则"}},
        {"id": "B", "text": "密码每九十天更换。", "metadata": {"title": "账号"}},
    ])
    # 只有“公司”一个泛词命中，不能覆盖“股票价格”这个完整问法。
    assert index.search("公司股票价格", min_coverage=0.5) == []
    assert index.search("公司制度", min_coverage=0.5)[0].id == "A"


def test_rrf_fuses_ranks_and_keeps_sources():
    a = SearchResult("A", "a", 0.9, {})
    b = SearchResult("B", "b", 0.8, {})
    c = SearchResult("C", "c", 0.7, {})
    fused = reciprocal_rank_fusion([("vector", [a, b]), ("bm25", [b, c])], top_k=3)
    assert fused[0].id == "B"
    assert fused[0].metadata["rrf_sources"] == ["vector#2", "bm25#1"]
    assert {item.id for item in fused} == {"A", "B", "C"}
    assert fused[0].score > fused[1].score


def test_hybrid_trace_and_category_filter(service):
    results = service.retrieve("密码多少天更换一次", mode="hybrid", category="IT")
    assert results
    assert all(r.metadata["category"] == "IT" for r in results)
    assert service.last_trace["mode"] == "hybrid"
