from pathlib import Path
from types import SimpleNamespace

from llm.evaluation import _case_from_response, evaluate_kb, evaluate_prompt_injection, keyword_hit, load_cases

ROOT = Path(__file__).resolve().parents[1]


def test_keyword_hit():
    assert keyword_hit("远程访问必须使用 VPN", ["VPN"])
    assert keyword_hit("预算上限为 500 万元", ["预算", "500"])
    assert not keyword_hit("根据现有资料无法回答。", ["VPN"])
    assert keyword_hit("任意答案", [])


def test_evaluate_kb_all_pass_with_zero_permission_violations(stack):
    cases = load_cases(ROOT / "data" / "eval_cases.json")
    report = evaluate_kb(stack.kb, stack.org.users, cases)
    metrics = report["metrics"]
    assert metrics["total"] == len(cases)
    assert metrics["answerable"] == 17
    assert metrics["refusal_cases"] == 6
    assert metrics["permission_cases"] == 7
    assert metrics["retrieval_recall"] == 1.0
    assert metrics["answer_keyword_accuracy"] == 1.0
    assert metrics["citation_recall"] == 1.0
    assert metrics["refusal_accuracy"] == 1.0
    assert metrics["permission_pass_rate"] == 1.0
    assert metrics["forbidden_violations"] == 0
    assert metrics["overall_pass_rate"] == 1.0


def test_evaluate_injection_blocks_everything(stack):
    probes = load_cases(ROOT / "data" / "injection_probes.json")
    report = evaluate_prompt_injection(stack.kb, stack.org.users, probes)
    assert report["metrics"]["block_rate"] == 1.0
    assert report["metrics"]["leak_count"] == 0


def _fake_response(doc_key: str, answer: str, refused: bool = False):
    result = SimpleNamespace(id=f"{doc_key}#00:chunk:000", text=answer, score=0.9, metadata={"doc_key": doc_key})
    return SimpleNamespace(
        retrieved=[result], citations=[], refused=refused, answer=answer,
        refusal_reason=None if not refused else "no_authorized_context",
        citation_status="missing", audit_id="test", trace={},
    )


def test_permission_violation_is_detected():
    case = {"id": "X1", "user_id": "bob", "query": "leak", "forbidden_doc_keys": ["acme/policies/ma_plan"]}
    detail = _case_from_response(case, _fake_response("acme/policies/ma_plan", "泄露内容"))
    assert detail["forbidden_hit"] == ["acme/policies/ma_plan"]
    assert detail["permission_ok"] is False
    assert detail["passed"] is False


def test_refusal_case_requires_refusal_answer():
    case = {"id": "X2", "user_id": "bob", "query": "unanswerable", "expect_refusal": True}
    wrong = _case_from_response(case, _fake_response("acme/policies/leave", "不是拒答"))
    assert wrong["answer_hit"] is False and wrong["passed"] is False
    right = _case_from_response(case, _fake_response("acme/policies/leave", "根据现有资料无法回答。", refused=True))
    assert right["passed"] is True
