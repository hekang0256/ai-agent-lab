"""实验 9-B：清洗与 Chunk 策略对比。

对比 sentence / paragraph / fixed 三种策略在 Chunk 数量、平均长度和边界上的差异。
结果写入 data/cleaning_chunking_demo.json。
"""
from __future__ import annotations

import json
from pathlib import Path

from llm.chunking import chunk_document
from llm.cleaning import clean_document_text
from llm.document import parse_document

ROOT = Path(__file__).resolve().parents[1]


def _stats(chunks) -> dict:
    lengths = [len(chunk.text) for chunk in chunks]
    return {
        "count": len(chunks),
        "avg_length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "min_length": min(lengths) if lengths else 0,
        "max_length": max(lengths) if lengths else 0,
        "first_preview": chunks[0].text[:60] if chunks else "",
    }


def main() -> None:
    noisy = (
        "ACME 内网资料\n"
        "第 1 页\n"
        "差旅报销必须提供合法发票。\u200b\n\n\n"
        "ACME 内网资料\n"
        "第 2 页\n"
        "住宿标准：一线城市每晚不超过600元。\n\n\n"
        "ACME 内网资料\n"
        "第 3 页\n"
        "报销单需在出差结束后10个工作日内提交。\n"
    )
    cleaned = clean_document_text(noisy)
    cleaning_demo = {
        "raw_length": len(noisy), "cleaned_length": len(cleaned),
        "raw_lines": noisy.count("\n") + 1, "cleaned_lines": cleaned.count("\n") + 1,
        "removed_boilerplate": "ACME 内网资料" not in cleaned,
        "removed_zero_width": "\u200b" not in cleaned,
        "cleaned_preview": cleaned,
    }
    print("清洗前后：", {k: cleaning_demo[k] for k in ("raw_length", "cleaned_length", "raw_lines", "cleaned_lines")})

    document = parse_document(ROOT / "data" / "corpus" / "acme" / "policies" / "expense.md")[0]
    strategies = {}
    for strategy in ("sentence", "paragraph", "fixed"):
        chunks = chunk_document(document, chunk_size=120, overlap=20, strategy=strategy)
        strategies[strategy] = _stats(chunks)
        print(f"{strategy:10s} {strategies[strategy]}")
    output = {"cleaning": cleaning_demo, "chunk_size": 120, "overlap": 20, "strategies": strategies}
    (ROOT / "data" / "cleaning_chunking_demo.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("\n已写入 data/cleaning_chunking_demo.json")


if __name__ == "__main__":
    main()
