"""实验 9-E：Citation / Evidence / Audit 全链路追踪。

同一问题分别由有权限与无权限用户提问：
- 有权限：返回 Evidence、Citation、版本与密级；
- 无权限：拒答，但 Trace 与审计仍记录“候选被权限拒绝”，便于定位问题。
结果写入 data/citation_demo.json 与 data/audit_demo.json。
"""
from __future__ import annotations

import json
from pathlib import Path

from apps.kb_cli import create_stack

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("alice", "远程访问内网必须使用什么？", "policies"),
    ("bob", "远程访问内网必须使用什么？", "policies"),
    ("dave", "Apollo 项目预算上限是多少？", "policies"),
    ("bob", "Apollo 项目预算上限是多少？", "policies"),
]


def main() -> None:
    stack = create_stack(use_mock=True)
    stack.ingest()
    results = []
    for user_id, query, kb in CASES:
        user = stack.org.user(user_id)
        answer = stack.kb.answer(user, query, kb=kb)
        results.append(answer.to_dict())
        print(f"\n[{user_id}] {query}")
        print(f"  回答：{answer.answer[:80]}")
        print(f"  拒答={answer.refused} reason={answer.refusal_reason} trace={answer.trace}")
        for citation in answer.citations:
            print(f"  citation [{citation.index}] {citation.doc_key} v{citation.version} "
                  f"({citation.classification}) chunk={citation.chunk_id}")
        print(f"  evidence={len(answer.evidence)} audit={answer.audit_id}")

    output = {
        "cases": results,
        "audit": stack.kb.audit.to_list(),
    }
    (ROOT / "data" / "citation_demo.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    audit_path = ROOT / "data" / "audit_demo.jsonl"
    audit_path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in stack.kb.audit.to_list()) + "\n",
        encoding="utf-8",
    )
    print(f"\n已写入 data/citation_demo.json 与 {audit_path.name}")


if __name__ == "__main__":
    main()
