import pytest

from llm.client import ChatResponse
from llm.query import LLMQueryProcessor, RuleBasedQueryProcessor
from llm.rerank import HeuristicReranker, LLMReranker
from llm.vector_store import SearchResult


class StubLLM:
    def __init__(self, content):
        self.content = content

    def chat(self, messages, **kwargs):
        return ChatResponse(content=self.content, model="stub")


def test_rule_rewrite_and_multi_query():
    processor = RuleBasedQueryProcessor()
    rewritten = processor.rewrite("密码多久得换？")
    assert "密码更换期限" in rewritten
    queries = processor.multi_query("密码多久得换？")
    assert queries[0] == "密码多久得换？"
    assert len(queries) == 3
    assert len(set(queries)) == 3


def test_llm_query_processor_json():
    processor = LLMQueryProcessor(StubLLM('{"query":"密码更换期限"}'))
    assert processor.rewrite("密码多久换") == "密码更换期限"
    processor = LLMQueryProcessor(StubLLM('{"queries":["密码修改周期","账号密码规定"]}'))
    assert processor.multi_query("密码多久换")[0] == "密码多久换"


def test_llm_query_processor_rejects_non_json():
    processor = LLMQueryProcessor(StubLLM("not json"))
    with pytest.raises(ValueError):
        processor.rewrite("密码")


def test_heuristic_rerank_moves_covering_document_up():
    results = [
        SearchResult("A", "远程办公保持在线", 0.8, {"title": "远程办公"}),
        SearchResult("B", "密码每九十天更换一次", 0.7, {"title": "账号管理"}),
    ]
    ranked = HeuristicReranker().rerank("密码多久更换", results, top_k=1)
    assert ranked[0].id == "B"
    assert ranked[0].metadata["before_rank"] == 2


def test_llm_rerank_validates_ids_and_keeps_missing_candidates():
    llm = StubLLM('{"scores":[{"id":"A","score":2},{"id":"B","score":9},{"id":"FAKE","score":10}]}')
    results = [SearchResult("A", "a", 0.9, {}), SearchResult("B", "b", 0.8, {}), SearchResult("C", "c", 0.7, {})]
    ranked = LLMReranker(llm).rerank("q", results, top_k=3)
    assert [r.id for r in ranked] == ["B", "A", "C"]
    assert ranked[-1].score == 0


def test_multi_query_trace(service):
    results = service.retrieve("密码多久得换", mode="multi_query", rewrite=True)
    assert results
    assert len(service.last_trace["queries"]) == 3
    assert service.last_trace["queries"][0] == "密码多久得换"
    assert "rrf_sources" in results[0].metadata
