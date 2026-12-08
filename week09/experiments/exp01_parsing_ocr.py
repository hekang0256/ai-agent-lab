"""实验 9-A：多格式解析与 OCR 分支。

真实生成 Word/Excel/PPT/PDF 文件再解析；扫描版 PDF 无文本层时走 OCR 抽象。
结果写入 data/parsing_demo.json。
"""
from __future__ import annotations

import json
from pathlib import Path

from llm.document import parse_document
from llm.ocr import MockOCR
from scripts.sample_files import build_all_samples

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    samples = build_all_samples(ROOT / "data" / "generated")
    ocr = MockOCR(default="扫描件 OCR 文本：远程访问必须使用 VPN，密码每90天更换。")
    output = []
    for kind, path in samples.items():
        documents = parse_document(path, ocr_backend=ocr)
        entry = {
            "kind": kind, "file": str(path.relative_to(ROOT)), "documents": len(documents),
            "items": [
                {
                    "id": document.id, "title": document.title,
                    "text_length": len(document.text), "category": document.category,
                    "section": document.section, "metadata": document.metadata,
                    "preview": document.text[:60],
                }
                for document in documents
            ],
        }
        output.append(entry)
        print(f"{kind:12s} {path.name:24s} documents={len(documents)}")
        for document in documents:
            print(f"  - {document.title} | len={len(document.text)} | meta={document.metadata}")
    (ROOT / "data" / "parsing_demo.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("\n已写入 data/parsing_demo.json")


if __name__ == "__main__":
    main()
