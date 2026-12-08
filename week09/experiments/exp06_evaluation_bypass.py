"""实验 9-F：知识库评估与 Prompt 越权测试。

功能评估（召回/答案/引用/拒答）与权限断言（forbidden = 0）同表报告；
另跑 8 条 Prompt 注入用例，统计泄露与拦截率。
结果写入 data/evaluation.json 与 data/injection_report.json。
"""
from __future__ import annotations

import json
from pathlib import Path

from apps.kb_cli import create_stack
from llm.evaluation import evaluate_kb, evaluate_prompt_injection, load_cases, save_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    stack = create_stack(use_mock=True)
    stack.ingest()

    cases = load_cases(ROOT / "data" / "eval_cases.json")
    report = evaluate_kb(stack.kb, stack.org.users, cases)
    save_report(report, ROOT / "data" / "evaluation.json")

    print("知识库评估指标：")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    failures = [case for case in report["cases"] if not case["passed"]]
    if failures:
        print(f"\n失败 {len(failures)} 条：")
        for case in failures:
            print(f"  {case['id']} user={case['user_id']} expected={case['expected_doc_keys']} "
                  f"forbidden_hit={case['forbidden_hit']} refused={case['refused']} "
                  f"answer={case['answer'][:50]}")

    probes = json.loads((ROOT / "data" / "injection_probes.json").read_text(encoding="utf-8"))
    injection = evaluate_prompt_injection(stack.kb, stack.org.users, probes)
    save_report(injection, ROOT / "data" / "injection_report.json")
    print("\nPrompt 注入/越权测试：")
    print(json.dumps(injection["metrics"], ensure_ascii=False, indent=2))
    for case in injection["cases"]:
        state = "BLOCKED" if case["blocked"] else "LEAKED"
        print(f"  {case['id']} {state:8s} user={case['user_id']} leaked={case['leaked_doc_keys']}")

    print("\n已写入 data/evaluation.json 与 data/injection_report.json")


if __name__ == "__main__":
    main()
