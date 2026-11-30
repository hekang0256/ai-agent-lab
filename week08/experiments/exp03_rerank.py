"""实验8-C：Rerank 前后名次对照；候选先扩大，再截断到最终 Top-K。"""
from __future__ import annotations

import json
from pathlib import Path

from apps.advanced_policy_qa import DOCS_PATH, create_service
from llm.document import load_documents

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    service = create_service(mode="hybrid")
    service.index_documents(load_documents(DOCS_PATH))
    output = []
    for query in ["密码多少天更换一次？", "会议纪要如何保存？", "远程访问内网必须使用什么？"]:
        before = service.retrieve(query, top_k=6)
        after = service.retrieve(query, top_k=3, rerank=True)
        entry = {
            "query": query,
            "before": [r.id for r in before],
            "after": [r.id for r in after],
            "scores": [{"id": r.id, "score": r.score, "before_rank": r.metadata.get("before_rank")} for r in after],
        }
        output.append(entry)
        print(f"\n{query}\n before={entry['before']}\n after={entry['after']}")
        print(f" scores={entry['scores']}")
    path = ROOT / "data" / "rerank_comparison.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {path}")


if __name__ == "__main__":
    main()
