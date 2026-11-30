import pytest

from llm.rag import INSUFFICIENT_ANSWER


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid", "multi_query"])
def test_all_modes_answer_with_trace(service, mode):
    service.mode = mode
    response = service.answer("密码多少天更换一次？")
    assert response.answer
    assert response.trace["mode"] == mode
    assert response.citations


def test_mode_specific_retrieve(service):
    results = service.retrieve("会议纪要如何保存", mode="bm25")
    assert results
    assert service.last_trace["mode"] == "bm25"


def test_irrelevant_query_refuses(service):
    response = service.answer("今天中午吃什么？")
    assert response.refused
    assert response.answer == INSUFFICIENT_ANSWER


def test_rewrite_and_rerank_are_recorded(service):
    results = service.retrieve("密码多久得换", rewrite=True, rerank=True)
    assert results
    assert "密码更换期限" in service.last_trace["retrieval_query"]
    assert "rerank" in service.last_trace


def test_load_retrieval_state_rebuilds_bm25(service):
    service.bm25.clear()
    assert service.bm25.count() == 0
    service.load_retrieval_state()
    assert service.bm25.count() == service.store.count()


def test_unknown_mode_rejected(service):
    with pytest.raises(ValueError):
        service.retrieve("密码", mode="not-a-mode")
