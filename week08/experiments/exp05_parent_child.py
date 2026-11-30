"""实验8-E：Child 精准召回，Parent 补回审批条件、例外和上下文。"""
from __future__ import annotations

import json
from pathlib import Path

from apps.advanced_policy_qa import create_service
from llm.document import load_documents

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    service = create_service(mode="parent_child")
    service.parent_size = 240
    service.child_size = 70
    service.child_overlap = 10
    documents = load_documents(ROOT / "data" / "docs" / "long_policy.md")
    stats = service.index_documents(documents)
    print(f"documents={stats.documents}, parents={len(service.parents)}, children={stats.chunks}")
    output = {"parents": len(service.parents), "children": stats.chunks, "queries": []}
    for query in ["连续三天以上的年假由谁审批？", "住宿发票超标怎么处理？", "离职当天要关闭哪些权限？"]:
        results = service.retrieve(query, top_k=2)
        entry = {"query": query, "parents": [
            {"parent_id": r.id, "document_id": r.metadata["document_id"],
             "matched_child_ids": r.metadata["matched_child_ids"], "text": r.text}
            for r in results
        ]}
        output["queries"].append(entry)
        print(f"\n{query}")
        for result in results:
            print(f"  {result.id} matched={result.metadata['matched_child_ids']} text_len={len(result.text)}")
    path = ROOT / "data" / "parent_child_demo.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {path}")


if __name__ == "__main__":
    main()
