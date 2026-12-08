"""企业知识库的访问控制：租户隔离 + 密级 + 部门/角色/用户白名单。

核心原则：
1. **租户是硬边界**：无论 Query 写什么，跨租户文档永不进入候选。
2. **权限只看用户身份与文档 ACL**，不看用户输入。因此 Prompt 注入无法改变可检索范围。
3. 密级越高，越需要显式授权；confidential/secret 只对白名单或特权角色开放。
"""
from __future__ import annotations

from dataclasses import dataclass, field

CLASSIFICATION_LEVELS = {"public": 0, "internal": 1, "confidential": 2, "secret": 3}

PRIVILEGED_ROLES = {
    "confidential": frozenset({"admin", "compliance", "security"}),
    "secret": frozenset({"admin"}),
}


@dataclass(frozen=True)
class User:
    id: str
    tenant: str
    department: str
    roles: frozenset[str] = frozenset()
    name: str = ""

    @classmethod
    def from_dict(cls, payload: dict) -> "User":
        return cls(
            id=payload["id"], tenant=payload["tenant"], department=payload["department"],
            roles=frozenset(payload.get("roles", [])), name=payload.get("name", payload["id"]),
        )


@dataclass
class DocumentACL:
    tenant: str
    classification: str = "internal"
    owner_department: str | None = None
    allowed_departments: set[str] = field(default_factory=set)
    allowed_roles: set[str] = field(default_factory=set)
    allowed_users: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.classification not in CLASSIFICATION_LEVELS:
            raise ValueError(f"未知密级 {self.classification}，可选 {sorted(CLASSIFICATION_LEVELS)}")
        self.allowed_departments = set(self.allowed_departments)
        self.allowed_roles = set(self.allowed_roles)
        self.allowed_users = set(self.allowed_users)

    @classmethod
    def from_dict(cls, tenant: str, payload: dict | None) -> "DocumentACL":
        payload = payload or {}
        return cls(
            tenant=tenant,
            classification=payload.get("classification", "internal"),
            owner_department=payload.get("owner_department"),
            allowed_departments=set(payload.get("allowed_departments", [])),
            allowed_roles=set(payload.get("allowed_roles", [])),
            allowed_users=set(payload.get("allowed_users", [])),
        )

    @property
    def has_grants(self) -> bool:
        return bool(self.allowed_departments or self.allowed_roles or self.allowed_users)

    def to_dict(self) -> dict:
        return {
            "tenant": self.tenant,
            "classification": self.classification,
            "owner_department": self.owner_department,
            "allowed_departments": sorted(self.allowed_departments),
            "allowed_roles": sorted(self.allowed_roles),
            "allowed_users": sorted(self.allowed_users),
        }


def _matches_grants(user: User, acl: DocumentACL) -> bool:
    if user.id in acl.allowed_users:
        return True
    if acl.allowed_roles & set(user.roles):
        return True
    if acl.allowed_departments and user.department in acl.allowed_departments:
        return True
    return False


def _is_privileged(user: User, classification: str) -> bool:
    return bool(PRIVILEGED_ROLES.get(classification, frozenset()) & set(user.roles))


def can_access(user: User, acl: DocumentACL) -> bool:
    """唯一授权入口。注意：函数签名里没有 query，用户输入无从影响授权结果。"""
    if user.tenant != acl.tenant:
        return False
    classification = acl.classification
    if classification == "public":
        return True
    if classification == "internal":
        return True if not acl.has_grants else _matches_grants(user, acl)
    return _matches_grants(user, acl) or _is_privileged(user, classification)


def explain_access(user: User, acl: DocumentACL) -> str:
    if user.tenant != acl.tenant:
        return f"拒绝：租户不一致（用户 {user.tenant} / 文档 {acl.tenant}）"
    if can_access(user, acl):
        return f"允许：{acl.classification}"
    return f"拒绝：密级 {acl.classification} 未被授权"
