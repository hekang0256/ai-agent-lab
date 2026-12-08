"""入库清单：把“文件”绑定到租户、知识库、逻辑文档键与 ACL。

解析器只关心文件内容，清单负责企业语义：
- tenant：多租户硬隔离
- kb：同一租户下的多个知识库（制度/项目/产品）
- doc_key：版本与增量索引的逻辑主键
- classification / allowed_*：文档权限
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .acl import DocumentACL


@dataclass
class ManifestEntry:
    path: Path
    tenant: str
    kb: str
    doc_key: str
    title: str
    category: str = "未分类"
    classification: str = "internal"
    owner_department: str | None = None
    allowed_departments: list[str] = field(default_factory=list)
    allowed_roles: list[str] = field(default_factory=list)
    allowed_users: list[str] = field(default_factory=list)

    @property
    def acl(self) -> DocumentACL:
        return DocumentACL(
            tenant=self.tenant, classification=self.classification,
            owner_department=self.owner_department,
            allowed_departments=set(self.allowed_departments),
            allowed_roles=set(self.allowed_roles),
            allowed_users=set(self.allowed_users),
        )

    def to_dict(self) -> dict:
        return {
            "path": str(self.path), "tenant": self.tenant, "kb": self.kb,
            "doc_key": self.doc_key, "title": self.title, "category": self.category,
            "classification": self.classification, "owner_department": self.owner_department,
            "allowed_departments": self.allowed_departments,
            "allowed_roles": self.allowed_roles, "allowed_users": self.allowed_users,
        }


def load_manifest(path: str | Path, *, base_dir: str | Path | None = None) -> list[ManifestEntry]:
    path = Path(path)
    base = Path(base_dir) if base_dir is not None else path.parent.parent
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("manifest 必须是数组")
    entries = []
    for item in payload:
        file_path = Path(item["path"])
        if not file_path.is_absolute():
            file_path = base / file_path
        entries.append(ManifestEntry(
            path=file_path, tenant=item["tenant"], kb=item["kb"],
            doc_key=item["doc_key"], title=item["title"],
            category=item.get("category", "未分类"),
            classification=item.get("classification", "internal"),
            owner_department=item.get("owner_department"),
            allowed_departments=list(item.get("allowed_departments", [])),
            allowed_roles=list(item.get("allowed_roles", [])),
            allowed_users=list(item.get("allowed_users", [])),
        ))
    keys = [entry.doc_key for entry in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("manifest 中 doc_key 必须唯一")
    return entries
