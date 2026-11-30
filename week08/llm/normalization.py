"""评估前文本归一化：Markdown、空白、英文大小写与常见中文数字。"""
from __future__ import annotations

import re

DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
          "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
UNITS = {"十": 10, "百": 100, "千": 1000}
NUMBER_PATTERN = re.compile(
    r"(?P<number>[零〇一二两三四五六七八九十百千万亿]+|(?<!\d)\d+(?:\.\d+)?)(?P<unit>个工作日|万元|个月|工作日|天|日|号|家|元)"
)


def _section_to_int(text: str) -> int:
    total = 0
    current = 0
    for char in text:
        if char in DIGITS:
            current = DIGITS[char]
        elif char in UNITS:
            if current == 0:
                current = 1
            total += current * UNITS[char]
            current = 0
    return total + current


def chinese_number_to_int(text: str) -> int:
    if not text:
        raise ValueError("空数字")
    if "亿" in text:
        left, _, right = text.partition("亿")
        return (_section_to_int(left) or 1) * 100000000 + (chinese_number_to_int(right) if right else 0)
    if "万" in text:
        left, _, right = text.partition("万")
        return (_section_to_int(left) or 1) * 10000 + (_section_to_int(right) if right else 0)
    return _section_to_int(text)


def _normalize_number_match(match: re.Match) -> str:
    raw = match.group("number")
    value = int(raw) if raw.isdigit() else chinese_number_to_int(raw)
    unit = match.group("unit")
    if unit == "万元":
        return f"{value * 10000}元"
    if unit in {"天", "日", "号"}:
        return f"{value}天"
    return f"{value}{unit}"


def normalize_eval_text(text: str) -> str:
    """只做机械归一化，不把语义相似伪装成精确匹配。"""
    text = re.sub(r"[*_`#>\[\]()（）]", "", text).lower()
    text = NUMBER_PATTERN.sub(_normalize_number_match, text)
    return re.sub(r"\s+", "", text)


def keyword_hit(answer: str, keywords: list[str]) -> bool:
    normalized_answer = normalize_eval_text(answer)
    return all(normalize_eval_text(keyword) in normalized_answer for keyword in keywords)
