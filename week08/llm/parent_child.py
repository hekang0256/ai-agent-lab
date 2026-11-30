"""Parent-Child Retrieval：Child 负责精准召回，Parent 负责完整上下文。"""
from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk, chunk_document
from .document import SourceDocument
from .vector_store import SearchResult


@dataclass
class ParentChildIndex:
    parents: dict[str, Chunk]
    children: list[Chunk]


def build_parent_child(
    documents: list[SourceDocument], *, parent_size: int = 360,
    child_size: int = 100, child_overlap: int = 20,
) -> ParentChildIndex:
    if parent_size < child_size:
        raise ValueError("parent_size 必须不小于 child_size")
    parents: dict[str, Chunk] = {}
    children: list[Chunk] = []
    for document in documents:
        parent_chunks = chunk_document(
            document, chunk_size=parent_size, overlap=min(40, parent_size // 5),
        )
        for parent_chunk in parent_chunks:
            parent_id = f"{document.id}:parent:{parent_chunk.chunk_index:03d}"
            parent = Chunk(
                id=parent_id, document_id=document.id, text=parent_chunk.text,
                chunk_index=parent_chunk.chunk_index, start=parent_chunk.start, end=parent_chunk.end,
                title=document.title, category=document.category, source=document.source,
                metadata={**parent_chunk.metadata, "parent_id": parent_id},
            )
            parents[parent_id] = parent
            child_document = SourceDocument(
                id=parent_id, title=document.title, text=parent.text,
                category=document.category, source=document.source,
            )
            for child in chunk_document(child_document, chunk_size=child_size, overlap=child_overlap):
                child_id = f"{parent_id}:child:{child.chunk_index:03d}"
                children.append(Chunk(
                    id=child_id, document_id=document.id, text=child.text,
                    chunk_index=child.chunk_index, start=child.start, end=child.end,
                    title=document.title, category=document.category, source=document.source,
                    metadata={
                        **child.metadata, "parent_id": parent_id, "parent_text": parent.text,
                        "parent_start": parent.start, "parent_end": parent.end,
                    },
                ))
    return ParentChildIndex(parents=parents, children=children)


def assemble_parents(
    child_results: list[SearchResult], parents: dict[str, Chunk], *, top_k: int = 3,
) -> list[SearchResult]:
    """按首个/最高名次 Child 的顺序去重 Parent，不把同一段重复塞进 Context。"""
    assembled: dict[str, SearchResult] = {}
    for child in child_results:
        parent_id = child.metadata.get("parent_id")
        if not parent_id:
            raise ValueError(f"Child {child.id} 缺少 parent_id")
        if parent_id in assembled:
            assembled[parent_id].metadata["matched_child_ids"].append(child.id)
            continue
        parent = parents.get(parent_id)
        parent_text = child.metadata.get("parent_text") or (parent.text if parent else "")
        if not parent_text:
            raise ValueError(f"找不到 Child {child.id} 对应的 Parent {parent_id}")
        assembled[parent_id] = SearchResult(
            id=parent_id, text=parent_text, score=child.score,
            metadata={
                **child.metadata, "parent_id": parent_id,
                "matched_child_ids": [child.id], "retrieval_granularity": "parent",
            },
        )
    return list(assembled.values())[:top_k]
