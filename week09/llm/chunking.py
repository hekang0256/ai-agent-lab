"""Chunking 策略：sentence（句边界 + overlap）与 paragraph（按段落打包）。

企业知识库没有“万能 Chunk 大小”：
- 制度条款适合句/段边界，避免把条件与例外拆散；
- 表格/清单适合按段落打包，稳定保留行结构；
- 固定长度最省事，但容易切断语义，只作为对照。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .document import SourceDocument

BOUNDARY_CHARS = "\n。！？!?；;"
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")

CHUNK_STRATEGIES = {"sentence", "paragraph", "fixed"}


@dataclass
class Chunk:
    id: str
    document_id: str
    text: str
    chunk_index: int
    start: int
    end: int
    title: str
    category: str
    source: str
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def embedding_text(self) -> str:
        prefix = self.section or self.title
        return f"{prefix}\n{self.text}"


def _choose_end(text: str, start: int, chunk_size: int) -> int:
    target = min(start + chunk_size, len(text))
    if target == len(text):
        return target
    minimum = start + chunk_size // 2
    candidates = [text.rfind(mark, minimum, target + 1) for mark in BOUNDARY_CHARS]
    boundary = max(candidates)
    return boundary + 1 if boundary >= minimum else target


def _chunk_sentence(text: str, *, chunk_size: int, overlap: int):
    start = 0
    while start < len(text):
        end = _choose_end(text, start, chunk_size)
        content = text[start:end].strip()
        if content:
            yield content, start, end
        if end >= len(text):
            break
        next_start = max(0, end - overlap)
        if next_start <= start:
            next_start = end
        start = next_start


def _chunk_fixed(text: str, *, chunk_size: int, overlap: int):
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        content = text[start:end].strip()
        if content:
            yield content, start, end
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)


def _chunk_paragraph(text: str, *, chunk_size: int, overlap: int):
    """按段落边界打包；超长段落退化为句边界切分。"""
    paragraphs = [p.strip() for p in PARAGRAPH_SPLIT.split(text) if p.strip()]
    start = 0
    buffer = ""
    for paragraph in paragraphs:
        position = text.find(paragraph, start)
        if position < 0:
            position = start
        if len(paragraph) > chunk_size:
            if buffer:
                yield buffer, start, position
                buffer = ""
            for content, inner_start, inner_end in _chunk_sentence(
                paragraph, chunk_size=chunk_size, overlap=overlap,
            ):
                yield content, position + inner_start, position + inner_end
            start = position + len(paragraph)
            continue
        candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) > chunk_size and buffer:
            yield buffer, start, position
            buffer = paragraph
            start = position
        else:
            buffer = candidate
    if buffer:
        yield buffer, start, start + len(buffer)


def chunk_document(
    document: SourceDocument, *, chunk_size: int = 220, overlap: int = 40,
    strategy: str = "sentence",
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"未知 chunk 策略 {strategy}，可选 {sorted(CHUNK_STRATEGIES)}")
    text = document.text
    if strategy == "sentence":
        pieces = _chunk_sentence(text, chunk_size=chunk_size, overlap=overlap)
    elif strategy == "paragraph":
        pieces = _chunk_paragraph(text, chunk_size=chunk_size, overlap=overlap)
    else:
        pieces = _chunk_fixed(text, chunk_size=chunk_size, overlap=overlap)

    chunks = []
    for content, start, end in pieces:
        index = len(chunks)
        chunks.append(Chunk(
            id=f"{document.id}:chunk:{index:03d}", document_id=document.id,
            text=content, chunk_index=index, start=start, end=end,
            title=document.title, category=document.category, source=document.source,
            section=document.section,
            metadata={
                **document.metadata, "start": start, "end": end,
                "section": document.section, "chunk_strategy": strategy,
            },
        ))
    return chunks


def chunk_documents(
    documents: list[SourceDocument], *, chunk_size: int = 220, overlap: int = 40,
    strategy: str = "sentence",
) -> list[Chunk]:
    return [
        chunk for document in documents
        for chunk in chunk_document(document, chunk_size=chunk_size, overlap=overlap, strategy=strategy)
    ]
