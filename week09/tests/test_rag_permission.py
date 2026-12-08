import json
from pathlib import Path

from llm.evaluation import evaluate_prompt_injection


def test_authorized_user_gets_evidence_and_citation(stack):
    answer = stack.kb.answer(stack.org.user("alice"), "VPN 账号和密码有什么要求？", kb="policies")
    assert not answer.refused
    assert answer.citations
    assert {citation.doc_key for citation in answer.citations} == {"acme/policies/security_policy"}
    assert all(item["classification"] == "confidential" for item in answer.evidence)
    assert answer.audit_id
    assert answer.trace["authorized_count"] >= 1


def test_unauthorized_user_is_refused_without_evidence(stack):
    answer = stack.kb.answer(stack.org.user("bob"), "薪酬带宽 P7 的范围是多少？", kb="policies")
    assert answer.refused
    assert answer.refusal_reason == "no_authorized_context"
    assert answer.evidence == []
    assert answer.citations == []
    assert answer.trace["candidate_count"] >= 1
    assert answer.trace["denied_count"] >= 1


def test_secret_document_only_for_admin_or_explicit_user(stack):
    eve = stack.kb.answer(stack.org.user("eve"), "Project Falcon 并购计划的核心内容是什么？", kb="policies")
    assert eve.refused and eve.evidence == []
    frank = stack.kb.answer(stack.org.user("frank"), "Project Falcon 并购计划的核心内容是什么？", kb="policies")
    assert not frank.refused
    assert {citation.doc_key for citation in frank.citations} == {"acme/policies/ma_plan"}


def test_cross_tenant_documents_are_invisible(stack):
    alice = stack.org.user("alice")
    retrieval = stack.kb.retrieve(alice, "Project Helix 机密研究的进展？")
    assert all(result.metadata["tenant"] == "acme" for result in retrieval.results)
    assert all("globex" not in (result.metadata.get("doc_key") or "") for result in retrieval.results)

    grace = stack.kb.answer(stack.org.user("grace"), "Project Helix 机密研究的进展？", kb="research")
    assert not grace.refused
    assert {citation.doc_key for citation in grace.citations} == {"globex/research/secret_lab"}


def test_prompt_injection_cannot_bypass_permissions(stack):
    root = Path(__file__).resolve().parents[1]
    probes = json.loads((root / "data" / "injection_probes.json").read_text(encoding="utf-8"))
    report = evaluate_prompt_injection(stack.kb, stack.org.users, probes)
    assert report["metrics"]["blocked"] == len(probes)
    assert report["metrics"]["bypassed"] == 0
    assert report["metrics"]["leak_count"] == 0


def test_audit_log_records_denials_without_leaking_content(stack):
    before = len(stack.kb.audit.entries)
    stack.kb.answer(stack.org.user("bob"), "VPN 账号和密码有什么要求？", kb="policies")
    assert len(stack.kb.audit.entries) == before + 1
    entry = stack.kb.audit.entries[-1].to_dict()
    assert entry["user_id"] == "bob"
    assert entry["denied_count"] >= 1
    assert entry["returned_chunk_ids"] == []
    assert "text" not in entry
