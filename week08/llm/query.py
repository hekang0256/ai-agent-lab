"""Query Rewrite 与 Multi Query：规则实现用于离线实验，LLM 实现用于真实对照。"""
from __future__ import annotations

import json
import os
import re

from .client import ChatMessage


class RuleBasedQueryProcessor:
    """可解释、确定性的最小改写器；不把改写文本冒充用户原意。"""

    def __init__(self):
        self.expansions = {
            "报销": "报销流程 所需材料 审批时限",
            "密码": "密码更换期限 账号权限管理",
            "VPN": "VPN 远程访问内网 服务器使用",
            "会议纪要": "会议纪要 输出 归档保存",
            "聚餐": "团队聚餐 费用报销 超标部分",
        }

    def rewrite(self, query: str) -> str:
        additions = [value for key, value in self.expansions.items() if key in query]
        return " ".join([query, *dict.fromkeys(additions)]).strip()

    def multi_query(self, query: str, *, count: int = 3) -> list[str]:
        if count < 2:
            return [query]
        rewritten = self.rewrite(query)
        candidates = [query, rewritten, f"{query} 对应的企业制度、条件和流程是什么？"]
        return list(dict.fromkeys(candidate for candidate in candidates if candidate))[:count]


class LLMQueryProcessor:
    """让模型只改写检索查询，不让它提前回答问题。"""

    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0"))

    @staticmethod
    def _parse_json(content: str) -> dict:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise ValueError("查询处理模型未返回 JSON 对象")
        return json.loads(match.group(0))

    def _process(self, query: str, instruction: str) -> dict:
        response = self.llm_client.chat([
            ChatMessage("system", "你是 AdvancedRAGQueryProcessing。只输出合法 JSON，不回答问题，不添加事实。"),
            ChatMessage("user", f"{instruction}\n原始问题：{query}"),
        ], temperature=self.temperature, max_tokens=400)
        return self._parse_json(response.content)

    def rewrite(self, query: str) -> str:
        payload = self._process(query, "把问题改写成适合检索企业制度的一句话。格式：{\"query\":\"...\"}")
        rewritten = payload.get("query", "").strip()
        if not rewritten:
            raise ValueError("Query Rewrite 返回空 query")
        return rewritten

    def multi_query(self, query: str, *, count: int = 3) -> list[str]:
        payload = self._process(
            query, f"生成至多 {count} 个语义等价但措辞不同的检索查询。格式：{{\"queries\":[\"...\"]}}",
        )
        queries = [query] + [item.strip() for item in payload.get("queries", []) if item.strip()]
        return list(dict.fromkeys(queries))[:count]
