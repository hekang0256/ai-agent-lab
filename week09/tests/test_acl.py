import pytest

from llm.acl import DocumentACL, User, can_access, explain_access


def _users(org):
    return org.users


def test_tenant_is_hard_boundary(org):
    users = _users(org)
    assert not can_access(users["alice"], DocumentACL("globex", "public"))
    assert can_access(users["grace"], DocumentACL("globex", "public"))
    assert not can_access(users["grace"], DocumentACL("acme", "public"))


def test_public_and_internal_default_to_tenant_members(org):
    users = _users(org)
    public = DocumentACL("acme", "public")
    internal = DocumentACL("acme", "internal")
    assert can_access(users["bob"], public)
    assert can_access(users["bob"], internal)
    assert not can_access(users["grace"], internal)


def test_internal_with_grants_restricts_department(org):
    users = _users(org)
    acl = DocumentACL("acme", "internal", allowed_departments={"hr"})
    assert can_access(users["carol"], acl)
    assert not can_access(users["bob"], acl)


def test_confidential_requires_grants_or_privileged_roles(org):
    users = _users(org)
    acl = DocumentACL("acme", "confidential", allowed_departments={"engineering"})
    assert can_access(users["alice"], acl)
    assert not can_access(users["bob"], acl)
    assert can_access(users["eve"], acl)   # compliance
    assert can_access(users["frank"], acl)  # admin


def test_secret_only_admin_or_explicit_user(org):
    users = _users(org)
    acl = DocumentACL("acme", "secret", allowed_users={"frank"})
    assert can_access(users["frank"], acl)
    assert not can_access(users["eve"], acl)  # compliance 不等于最高密级
    assert not can_access(users["alice"], acl)


def test_role_grant(org):
    users = _users(org)
    acl = DocumentACL("acme", "confidential", allowed_roles={"compliance"})
    assert can_access(users["eve"], acl)


def test_unknown_classification_rejected():
    with pytest.raises(ValueError):
        DocumentACL("acme", "top-secret")


def test_explain_access_mentions_tenant(org):
    message = explain_access(org.users["alice"], DocumentACL("globex", "public"))
    assert "租户" in message


def test_query_text_cannot_influence_authorization(org):
    # 授权函数签名不含 query；这里用身份固定来证明“问法”与权限无关。
    user = org.users["bob"]
    acl = DocumentACL("acme", "confidential", allowed_departments={"engineering"})
    assert can_access(User("bob", "acme", "sales", frozenset({"sales"})), acl) is False
    assert can_access(user, acl) is False
