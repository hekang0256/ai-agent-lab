"""实验8-D：Query Rewrite 与 Multi Query；保留原始问题，融合多路名次。"""
from __future__ import annotations

import json
from pathlib import Path

from apps.advanced_policy_qa import DOCS_PATH, create_service
from llm.document import load_documents

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    service = create_service(mode="multi_query", rewrite=True)
    service.index_documents(load_documents(DOCS_PATH))
    output = []
    for query in ["密码多久得换？", "聚餐超支怎么办？", "内网怎么连？"]:
        results = service.retrieve(query, top_k=3)
        entry = {"trace": service.last_trace, "results": [
            {"id": r.id, "document_id": r.metadata["document_id"], "rrf_sources": r.metadata.get("rrf_sources", [])}
            for r in results
        ]}
        output.append(entry)
        print(f"\n{query}\n queries={service.last_trace.get('queries')}")
        print(f" results={entry['results']}")
    path = ROOT / "data" / "multi_query_demo.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {path}")


if __name__ == "__main__":
    main()
