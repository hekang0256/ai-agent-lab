"""实验8-A：BM25 词法检索——精确术语、数字与 ID 的优势。"""
from __future__ import annotations

import json
from pathlib import Path

from apps.advanced_policy_qa import DOCS_PATH, create_service
from llm.document import load_documents

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    service = create_service(mode="bm25")
    service.index_documents(load_documents(DOCS_PATH))
    output = []
    for query in ["会议纪要 归档", "VPN 服务器 权限", "团队聚餐 超标", "今天中午吃什么"]:
        results = service.retrieve(query, top_k=3)
        print(f"\n{query}")
        for result in results:
            print(f"  {result.score:.4f} {result.metadata['document_id']} {result.metadata['title']}")
        output.append({"query": query, "results": [
            {"id": result.id, "document_id": result.metadata["document_id"], "score": result.score}
            for result in results
        ]})
    path = ROOT / "data" / "bm25_demo.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {path}")


if __name__ == "__main__":
    main()
