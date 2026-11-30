"""实验8-F：同一 50 题上的 baseline / BM25 / Hybrid / Hybrid+Rerank 消融评估。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from apps.advanced_policy_qa import DOCS_PATH, create_service
from llm.document import load_documents
from llm.evaluation import compare_reports, evaluate, load_question_set, save_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="week08 离线消融评估")
    parser.add_argument("--resume", action="store_true", help="从各策略 checkpoint 续跑")
    args = parser.parse_args()
    documents = load_documents(DOCS_PATH)
    questions = load_question_set(ROOT / "data" / "eval_questions.json")
    strategies = {
        "baseline": {"mode": "vector"},
        "bm25": {"mode": "bm25"},
        "hybrid": {"mode": "hybrid"},
        "hybrid_rerank": {"mode": "hybrid", "rerank": True},
    }
    reports = {}
    for name, config in strategies.items():
        print(f"\n===== {name} =====")
        service = create_service(**config)
        service.index_documents(documents)
        checkpoint = ROOT / "data" / f"week08_{name}.checkpoint.json"
        report = evaluate(service, questions, checkpoint_path=checkpoint, resume=args.resume)
        reports[name] = {"configuration": config, **report}
        print(json.dumps(report["metrics"], ensure_ascii=False))
    comparison = compare_reports(reports)
    output = ROOT / "data" / "evaluation_comparison.json"
    save_report({"reports": reports, "comparison": comparison}, output)
    print("\n===== 总结 =====")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    print(f"结果已写入 {output}")


if __name__ == "__main__":
    main()
