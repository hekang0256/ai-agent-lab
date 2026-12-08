"""组织模型：租户、部门与用户，供权限评估和 CLI 使用。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .acl import User


@dataclass
class Organization:
    tenants: dict[str, dict] = field(default_factory=dict)
    users: dict[str, User] = field(default_factory=dict)

    def user(self, user_id: str) -> User:
        if user_id not in self.users:
            raise KeyError(f"未知用户 {user_id}")
        return self.users[user_id]

    def users_in_tenant(self, tenant: str) -> list[User]:
        return [user for user in self.users.values() if user.tenant == tenant]

    def departments(self, tenant: str) -> list[str]:
        return list(self.tenants.get(tenant, {}).get("departments", []))


def load_organization(path: str | Path) -> Organization:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    users = {item["id"]: User.from_dict(item) for item in payload.get("users", [])}
    return Organization(tenants=payload.get("tenants", {}), users=users)
