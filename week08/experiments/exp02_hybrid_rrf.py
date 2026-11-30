"""实验8-B：Vector / BM25 / Hybrid+RRF 对照，观察互补而非直接加原始分。"""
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
    for query in ["团队聚餐超标部分谁承担？", "密码多少天更换一次？", "会议纪要如何保存？"]:
        entry = {"query": query, "modes": {}}
        print(f"\n== {query} ==")
        for mode in ["vector", "bm25", "hybrid"]:
            results = service.retrieve(query, mode=mode, top_k=3)
            entry["modes"][mode] = [
                {"id": r.id, "document_id": r.metadata["document_id"],
                 "score": round(r.score, 6), "rrf_sources": r.metadata.get("rrf_sources", [])}
                for r in results
            ]
            print(mode, [(r.metadata["document_id"], round(r.score, 4), r.metadata.get("rrf_sources", [])) for r in results])
        output.append(entry)
    path = ROOT / "data" / "hybrid_comparison.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {path}")


if __name__ == "__main__":
    main()
