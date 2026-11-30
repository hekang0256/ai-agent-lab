from llm.evaluation import _case_from_response, compare_reports
from llm.normalization import chinese_number_to_int, keyword_hit, normalize_eval_text
from llm.rag import Citation, RAGResponse
from llm.vector_store import SearchResult


def test_number_normalization():
    assert chinese_number_to_int("九十") == 90
    assert chinese_number_to_int("三十") == 30
    assert chinese_number_to_int("一百零五") == 105
    assert normalize_eval_text("每 **90天**") == normalize_eval_text("每九十天")
    assert normalize_eval_text("10万元") == normalize_eval_text("十万元")


def test_keyword_hit_with_markdown_and_numbers():
    assert keyword_hit("密码每 **90天** 更换", ["九十天"])
    assert keyword_hit("审批后 **5个工作日** 到账", ["五个工作日"])
    assert not keyword_hit("密码每30天更换", ["九十天"])


def test_citation_recall_precision_and_strict_are_separate():
    results = [
        SearchResult("A:c", "A", 0.9, {"document_id": "A", "title": "A", "source": "a"}),
        SearchResult("B:c", "B", 0.8, {"document_id": "B", "title": "B", "source": "b"}),
    ]
    citations = [Citation(1, "A:c", "A", "A", "a", 0.9, "A"), Citation(2, "B:c", "B", "B", "b", 0.8, "B")]
    response = RAGResponse("q", "90天 [1][2]", results, citations)
    case = _case_from_response({"id": "Q", "query": "q", "expected_document_ids": ["A"], "expected_answer_keywords": ["九十天"]}, response)
    assert case["answer_keyword_hit"]
    assert case["citation_hit"]
    assert case["citation_precision"] == 0.5
    assert not case["citation_strict_hit"]


def test_compare_reports_keeps_negative_delta():
    reports = {
        "baseline": {"metrics": {"retrieval_recall": 0.8, "answer_keyword_accuracy": 0.7, "citation_accuracy": 0.6, "overall_pass_rate": 0.5}},
        "hybrid": {"metrics": {"retrieval_recall": 0.9, "answer_keyword_accuracy": 0.7, "citation_accuracy": 0.6, "overall_pass_rate": 0.4}},
    }
    comparison = compare_reports(reports)
    assert comparison["hybrid"]["delta_vs_baseline"]["retrieval_recall"] == 0.1
    assert comparison["hybrid"]["delta_vs_baseline"]["overall_pass_rate"] == -0.1
