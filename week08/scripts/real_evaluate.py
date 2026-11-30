"""真实模型 50 题评估：需在 week08/.env 配置后显式执行。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from apps.advanced_policy_qa import DOCS_PATH, create_service, ensure_index
from llm.evaluation import evaluate, load_question_set, save_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="week08 真实模型评估")
    parser.add_argument("--mode", choices=["vector", "bm25", "hybrid", "multi_query", "parent_child"], default="hybrid")
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--llm-enhance", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "evaluation_real.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--docs", type=Path, default=DOCS_PATH)
    parser.add_argument("--rebuild", action="store_true", help="用当前真实 Embedding 强制重建索引")
    args = parser.parse_args()

    service = create_service(
        "pg", mode=args.mode, rewrite=args.rewrite,
        rerank=args.rerank, llm_enhance=args.llm_enhance,
    )
    ensure_index(service, args.docs, rebuild=args.rebuild)
    questions = load_question_set(ROOT / "data" / "eval_questions.json")
    report = evaluate(
        service, questions, checkpoint_path=args.output.with_suffix(".checkpoint.json"),
        resume=args.resume, pause_seconds=args.delay,
    )
    report = {
        "configuration": {
            "mode": args.mode, "rewrite": args.rewrite, "rerank": args.rerank,
            "llm_enhance": args.llm_enhance, "store": "pg",
            "embedding_model": getattr(service.embedding_client, "model", "unknown"),
        },
        **report,
    }
    save_report(report, args.output)
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"结果已写入 {args.output}")


if __name__ == "__main__":
    main()
