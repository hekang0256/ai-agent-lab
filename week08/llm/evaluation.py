"""Advanced RAG Evaluation：召回、答案、引用召回/精确率、拒答与断点续跑。

citation_recall：目标文档是否至少被引用一次；
citation_precision：引用中属于目标文档的比例；
citation_strict：week07 的旧口径，要求引用集合完全属于目标集合。
这些都不是逐句 NLI/ entailment，人工抽样仍然必要。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .normalization import keyword_hit
from .rag import INSUFFICIENT_ANSWER


def load_question_set(path: str | Path) -> list[dict]:
    questions = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(questions) < 50:
        raise ValueError(f"验收要求至少 50 条问题，当前只有 {len(questions)} 条")
    ids = [item["id"] for item in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("问题集 id 必须唯一")
    return questions


def _ratio(numerator: float, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _case_from_response(item: dict, response) -> dict:
    expected = set(item.get("expected_document_ids", []))
    retrieved = {r.metadata.get("document_id") for r in response.retrieved}
    cited = {c.document_id for c in response.citations}
    should_answer = bool(expected)
    retrieval_hit = not should_answer or bool(expected & retrieved)
    answer_hit = keyword_hit(response.answer, item.get("expected_answer_keywords", [])) if should_answer else INSUFFICIENT_ANSWER in response.answer
    citation_recall_hit = bool(expected & cited) and not response.invalid_citation_indexes
    citation_strict_hit = bool(cited) and cited <= expected and not response.invalid_citation_indexes
    citation_precision_value = len(expected & cited) / len(cited) if cited else 0.0
    citation_hit = citation_recall_hit if should_answer else response.refused
    refusal_correct = response.refused if not should_answer else not response.refused
    passed = (retrieval_hit and answer_hit and citation_hit and not response.refused) if should_answer else (response.refused and INSUFFICIENT_ANSWER in response.answer)
    return {
        "id": item["id"], "query": item["query"], "should_answer": should_answer,
        "expected_document_ids": sorted(expected), "retrieved_document_ids": sorted(retrieved),
        "cited_document_ids": sorted(cited), "retrieval_hit": retrieval_hit,
        "answer_keyword_hit": answer_hit, "citation_hit": citation_hit,
        "citation_recall_hit": citation_recall_hit,
        "citation_strict_hit": citation_strict_hit,
        "citation_precision": round(citation_precision_value, 4),
        "refusal_correct": refusal_correct, "passed": passed,
        "answer": response.answer, "citation_status": response.citation_status,
        "retrieval_trace": getattr(response, "trace", {}),
    }


def _metrics(cases: list[dict]) -> dict:
    answerable = [case for case in cases if case["should_answer"]]
    unanswerable = [case for case in cases if not case["should_answer"]]
    return {
        "total": len(cases), "answerable": len(answerable), "unanswerable": len(unanswerable),
        "retrieval_recall": _ratio(sum(c["retrieval_hit"] for c in answerable), len(answerable)),
        "answer_keyword_accuracy": _ratio(sum(c["answer_keyword_hit"] and c["refusal_correct"] for c in answerable), len(answerable)),
        "citation_accuracy": _ratio(sum(c["citation_hit"] for c in answerable), len(answerable)),
        "citation_precision": _ratio(sum(c["citation_precision"] for c in answerable), len(answerable)),
        "citation_strict_accuracy": _ratio(sum(c["citation_strict_hit"] for c in answerable), len(answerable)),
        "refusal_accuracy": _ratio(sum(c["passed"] for c in unanswerable), len(unanswerable)),
        "overall_pass_rate": _ratio(sum(c["passed"] for c in cases), len(cases)),
    }


def evaluate(
    service, questions: list[dict], *, top_k: int = 3,
    min_score: float = 0.35, checkpoint_path: str | Path | None = None,
    resume: bool = False, pause_seconds: float = 0.0,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    completed = {}
    if checkpoint and resume and checkpoint.exists():
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        completed = {case["id"]: case for case in payload.get("cases", [])}
        print(f"从 checkpoint 恢复 {len(completed)} 条：{checkpoint}")
    cases = []
    for item in questions:
        if item["id"] in completed:
            cases.append(completed[item["id"]])
            continue
        try:
            response = service.answer(item["query"], top_k=top_k, min_score=min_score)
        except Exception as error:
            if checkpoint:
                save_report({"complete": False, "failed_question_id": item["id"],
                             "error": f"{type(error).__name__}: {error}", "cases": cases}, checkpoint)
            raise RuntimeError(f"评估在 {item['id']} 中断，已完成 {len(cases)}/{len(questions)}；可用 --resume 继续") from error
        cases.append(_case_from_response(item, response))
        if checkpoint:
            save_report({"complete": len(cases) == len(questions), "cases": cases}, checkpoint)
        print(f"评估进度 {len(cases)}/{len(questions)}：{item['id']} {'PASS' if cases[-1]['passed'] else 'FAIL'}")
        if pause_seconds > 0 and len(cases) < len(questions):
            time.sleep(pause_seconds)
    return {"metrics": _metrics(cases), "cases": cases}


def compare_reports(reports: dict[str, dict]) -> dict:
    """按策略名输出指标和相对 baseline 的差值，不掩盖负收益。"""
    if "baseline" not in reports:
        raise ValueError("对比报告必须包含 baseline")
    baseline = reports["baseline"]["metrics"]
    comparison = {}
    for name, report in reports.items():
        metrics = report["metrics"]
        comparison[name] = {
            "metrics": metrics,
            "delta_vs_baseline": {
                key: round(metrics.get(key, 0) - baseline.get(key, 0), 4)
                for key in ["retrieval_recall", "answer_keyword_accuracy", "citation_accuracy", "overall_pass_rate"]
            },
        }
    return comparison


def save_report(report: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
