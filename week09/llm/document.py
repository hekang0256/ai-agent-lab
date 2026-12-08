"""多格式文档解析：Markdown / TXT / JSON / Word / PDF / Excel / PowerPoint。

统一产出 ``SourceDocument``，供后续清洗、分块、元数据与版本管理使用。
- Markdown/Word 的 ``##`` 标题拆分为多份文档，保留制度/章节边界。
- PDF 按页生成文档；无文本层时进入 OCR 分支。
- Excel 按工作表、PowerPoint 按幻灯片生成文档。
- 解析本身不负责权限；租户/KB/ACL 由入库清单（manifest）注入。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cleaning import clean_document_text
from .ocr import OCRBackend, get_ocr_backend

SUPPORTED_SUFFIXES = {
    ".json", ".md", ".markdown", ".txt",
    ".docx", ".pdf", ".xlsx", ".xlsm", ".pptx",
}


@dataclass
class SourceDocument:
    id: str
    title: str
    text: str
    category: str = "未分类"
    source: str = ""
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = self.id.strip()
        self.title = self.title.strip()
        self.text = clean_document_text(self.text)
        if not self.id:
            raise ValueError("文档 id 不能为空")
        if not self.title:
            raise ValueError(f"文档 {self.id} 的 title 不能为空")
        if not self.text:
            raise ValueError(f"文档 {self.id} 没有可索引文本")


def normalize_text(text: str) -> str:
    """兼容旧调用：统一走向新的清洗入口。"""
    return clean_document_text(text)


def _from_heading(heading: str, body: str, source: Path, fallback_id: str) -> SourceDocument:
    parts = [p.strip() for p in heading.split("|")]
    if len(parts) == 3:
        doc_id, category, title = parts
    else:
        doc_id, category, title = fallback_id, "未分类", heading.strip()
    return SourceDocument(
        id=doc_id or fallback_id, title=title or (doc_id or fallback_id),
        category=category or "未分类", text=body, source=str(source), section=title,
    )


def _parse_markdown_text(text: str, source: Path, *, fallback_title: str | None = None) -> list[SourceDocument]:
    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", text))
    if not matches:
        title = fallback_title or source.stem
        return [SourceDocument(source.stem, title, text, source=str(source), section=title)]
    documents = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            documents.append(_from_heading(match.group(1), body, source, f"{source.stem}-{i + 1}"))
    if not documents:
        raise ValueError(f"Markdown 没有正文: {source}")
    return documents


def _parse_json(path: Path) -> list[SourceDocument]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("JSON 语料必须是文档对象数组")
    return [
        SourceDocument(
            id=item["id"], title=item["title"], text=item["text"],
            category=item.get("category", "未分类"), source=str(path),
            section=item.get("section"), metadata=item.get("metadata", {}),
        )
        for item in payload
    ]


def _parse_docx(path: Path) -> list[SourceDocument]:
    from docx import Document

    word_doc = Document(str(path))
    lines: list[str] = []
    for paragraph in word_doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style is not None else ""
        if style in {"Heading 1", "标题 1"}:
            lines.append(f"## {text}")
        else:
            lines.append(text)
    for table_index, table in enumerate(word_doc.tables, 1):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            lines.append(f"表格 {table_index}")
            lines.extend(rows)
    return _parse_markdown_text("\n\n".join(lines), path)


def _ocr_pdf_page(page, ocr_backend: OCRBackend) -> str:
    chunks = []
    for image in page.images:
        try:
            result = ocr_backend.image_to_text(image.data)
        except Exception as error:
            raise RuntimeError(f"PDF OCR 失败：{error}") from error
        if result.text.strip():
            chunks.append(result.text.strip())
    return "\n".join(chunks)


def _parse_pdf(path: Path, ocr_backend: OCRBackend | None = None) -> list[SourceDocument]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        pages.append((page_number, page, text))
    has_text_layer = any(text for _, _, text in pages)
    documents = []
    for page_number, page, text in pages:
        ocr_used = False
        if not text:
            backend = ocr_backend or get_ocr_backend()
            text = _ocr_pdf_page(page, backend)
            ocr_used = bool(text.strip())
        if not text.strip():
            continue
        documents.append(SourceDocument(
            id=f"{path.stem}-p{page_number}",
            title=f"{path.stem}（第{page_number}页）",
            text=text, category="未分类", source=str(path),
            metadata={"page": page_number, "ocr": ocr_used, "text_layer": has_text_layer},
        ))
    if not documents:
        raise ValueError(f"PDF 未提取到文本（可能是扫描件且 OCR 未产出文本）: {path}")
    return documents


def _parse_xlsx(path: Path) -> list[SourceDocument]:
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    documents = []
    for sheet in workbook.worksheets:
        rows = []
        for row in sheet.iter_rows(values_only=True):
            cells = [str(value).strip() for value in row if value is not None and str(value).strip()]
            if cells:
                rows.append(" | ".join(cells))
        if not rows:
            continue
        documents.append(SourceDocument(
            id=f"{path.stem}-{sheet.title}", title=f"{path.stem} / {sheet.title}",
            text="\n".join(rows), category="表格", source=str(path),
            metadata={"sheet": sheet.title, "row_count": len(rows)},
        ))
    if not documents:
        raise ValueError(f"Excel 没有可索引内容: {path}")
    return documents


def _parse_pptx(path: Path) -> list[SourceDocument]:
    from pptx import Presentation

    presentation = Presentation(str(path))
    documents = []
    for slide_number, slide in enumerate(presentation.slides, 1):
        blocks = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                for paragraph in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in paragraph.runs).strip()
                    if text:
                        blocks.append(text)
            if getattr(shape, "has_table", False) and shape.table is not None:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        blocks.append(" | ".join(cells))
        if blocks:
            documents.append(SourceDocument(
                id=f"{path.stem}-s{slide_number}", title=f"{path.stem}（第{slide_number}页）",
                text="\n".join(blocks), category="演示", source=str(path),
                metadata={"slide": slide_number},
            ))
    if not documents:
        raise ValueError(f"PowerPoint 没有可索引文本: {path}")
    return documents


def parse_document(path: str | Path, *, ocr_backend: OCRBackend | None = None) -> list[SourceDocument]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"文档不存在: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _parse_json(path)
    if suffix in {".md", ".markdown"}:
        return _parse_markdown_text(path.read_text(encoding="utf-8-sig"), path)
    if suffix == ".txt":
        return [SourceDocument(path.stem, path.stem, path.read_text(encoding="utf-8-sig"), source=str(path))]
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix == ".pdf":
        return _parse_pdf(path, ocr_backend=ocr_backend)
    if suffix in {".xlsx", ".xlsm"}:
        return _parse_xlsx(path)
    if suffix == ".pptx":
        return _parse_pptx(path)
    raise ValueError(f"不支持的文档格式 {suffix}；支持 {sorted(SUPPORTED_SUFFIXES)}")


def load_documents(path: str | Path, *, ocr_backend: OCRBackend | None = None) -> list[SourceDocument]:
    """加载单个文件，或递归加载目录中的全部支持格式。"""
    path = Path(path)
    if path.is_file():
        return parse_document(path, ocr_backend=ocr_backend)
    if not path.is_dir():
        raise FileNotFoundError(f"语料路径不存在: {path}")
    documents = []
    for file_path in sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES):
        documents.extend(parse_document(file_path, ocr_backend=ocr_backend))
    if not documents:
        raise ValueError(f"目录中没有可解析文档: {path}")
    return documents
