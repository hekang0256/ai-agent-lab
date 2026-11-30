"""Rerank：离线词项覆盖实现 + 真实 LLM 批量打分实现。"""
from __future__ import annotations

import json
import os
import re

from .client import ChatMessage
from .retrieval import tokenize
from .vector_store import SearchResult

STOPWORDS = {"的", "了", "吗", "呢", "什么", "怎么", "哪些", "需要", "可以", "是否", "一次"}


class HeuristicReranker:
    """可复现的查询词覆盖重排；不是跨编码器，主要用于消融实验。"""

    def rerank(self, query: str, results: list[SearchResult], *, top_k: int = 3) -> list[SearchResult]:
        terms = {token for token in tokenize(query) if len(token) > 1 and token not in STOPWORDS}
        reranked = []
        for before_rank, result in enumerate(results, 1):
            text = f"{result.metadata.get('title', '')} {result.text}".lower()
            coverage = sum(term in text for term in terms) / max(len(terms), 1)
            phrase_bonus = 0.2 if query.strip().lower() in text else 0.0
            score = coverage + phrase_bonus + 0.1 * min(max(result.score, 0), 1)
            reranked.append(SearchResult(
                result.id, result.text, score,
                {**result.metadata, "before_rank": before_rank, "rerank_score": score},
            ))
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


class LLMReranker:
    """一次调用给全部候选打 0~10 分；校验 ID，缺漏候选不会被悄悄删除。"""

    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0"))

    def rerank(self, query: str, results: list[SearchResult], *, top_k: int = 3) -> list[SearchResult]:
        if not results:
            return []
        candidates = [{"id": result.id, "text": result.text} for result in results]
        response = self.llm_client.chat([
            ChatMessage("system", "你是 AdvancedRAGRerank。只评估证据回答问题的相关程度，只输出 JSON。"),
            ChatMessage("user", (
                f"问题：{query}\n候选：{json.dumps(candidates, ensure_ascii=False)}\n"
                "给每个 id 打 0~10 分，格式 {\"scores\":[{\"id\":\"...\",\"score\":0.0}]}。"
            )),
        ], temperature=self.temperature, max_tokens=800)
        match = re.search(r"\{.*\}", response.content, flags=re.S)
        if not match:
            raise ValueError("LLMReranker 未返回 JSON")
        payload = json.loads(match.group(0))
        valid_ids = {result.id for result in results}
        scores = {}
        for item in payload.get("scores", []):
            if item.get("id") in valid_ids:
                scores[item["id"]] = max(0.0, min(10.0, float(item["score"])))
        reranked = []
        for before_rank, result in enumerate(results, 1):
            score = scores.get(result.id, 0.0)
            reranked.append(SearchResult(
                result.id, result.text, score,
                {**result.metadata, "before_rank": before_rank, "rerank_score": score},
            ))
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]
