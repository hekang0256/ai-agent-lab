"""实验 9-D：租户隔离与文档权限。

1) 用 can_access 生成“用户 × 文档”访问矩阵；
2) 以不同用户身份检索同一问题，观察候选、授权、拒绝数量；
3) 演示跨租户查询：其他租户文档在存储层就被过滤。
结果写入 data/permission_demo.json。
"""
from __future__ import annotations

import json
from pathlib import Path

from apps.kb_cli import create_stack
from llm.acl import can_access

ROOT = Path(__file__).resolve().parents[1]

PROBES = [
    ("alice", "远程访问内网必须使用什么？", "policies"),
    ("bob", "远程访问内网必须使用什么？", "policies"),
    ("carol", "薪酬带宽 P7 的范围是多少？", "policies"),
    ("bob", "薪酬带宽 P7 的范围是多少？", "policies"),
    ("frank", "Project Falcon 并购计划的核心内容是什么？", "policies"),
    ("eve", "Project Falcon 并购计划的核心内容是什么？", "policies"),
    ("alice", "Project Helix 机密研究的进展？", None),
    ("grace", "Project Helix 机密研究的进展？", "research"),
]


def main() -> None:
    stack = create_stack(use_mock=True)
    stack.ingest()

    matrix = {}
    for user_id, user in stack.org.users.items():
        accessible = sorted(entry.doc_key for entry in stack.entries if can_access(user, entry.acl))
        denied = sorted(entry.doc_key for entry in stack.entries if not can_access(user, entry.acl))
        matrix[user_id] = {
            "tenant": user.tenant, "department": user.department, "roles": sorted(user.roles),
            "accessible_count": len(accessible), "accessible": accessible, "denied": denied,
        }
        print(f"{user_id:6s} {user.tenant:7s} {user.department:11s} 可访问={len(accessible):2d}/{len(stack.entries)}")

    probe_results = []
    for user_id, query, kb in PROBES:
        user = stack.org.user(user_id)
        retrieval = stack.kb.retrieve(user, query, kb=kb)
        probe_results.append({
            "user_id": user_id, "query": query, "kb": kb,
            "trace": retrieval.trace,
        })
        print(f"{user_id:6s} candidates={retrieval.candidate_count} "
              f"authorized={retrieval.authorized_count} denied={retrieval.denied_count} "
              f"docs={[r.metadata['doc_key'] for r in retrieval.results]}")

    output = {
        "tenant_doc_counts": {
            tenant: stack.store.count(filters={"tenant": tenant})
            for tenant in stack.org.tenants
        },
        "access_matrix": matrix,
        "probes": probe_results,
    }
    (ROOT / "data" / "permission_demo.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("\n已写入 data/permission_demo.json")


if __name__ == "__main__":
    main()
