"""文档清洗：抽取后的文本往往含页眉页脚、页码、零宽字符和重复空行。

清洗必须在 **Chunk 之前** 完成，否则这些噪声会被反复嵌入，既浪费 Token
又会让 BM25/向量把“第 3 页 / 内部资料 请勿外传”当成正文。
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

ZERO_WIDTH = "\u200b\u200c\u200d\ufeff\u2060"
PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*[-—–]?\s*第?\s*\d+\s*页?\s*[-—–]?\s*$"),
    re.compile(r"^\s*page\s*\d+(\s*of\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
]


def normalize_unicode(text: str) -> str:
    """只把全角字母/数字转半角，保留中文标点（，：。！？）的书写习惯。

    直接 NFKC 会把中文逗号、冒号变成 ASCII，改写原文，影响可读性与词法匹配。
    """
    out = []
    for ch in text:
        code = ord(ch)
        if 0xFF10 <= code <= 0xFF19 or 0xFF21 <= code <= 0xFF3A or 0xFF41 <= code <= 0xFF5A:
            out.append(chr(code - 0xFEE0))
        elif ch == "\u3000":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def clean_text(text: str) -> str:
    """基础清洗：换行、空白、零宽字符、控制符、连续空行。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = "".join(ch for ch in text if ch not in ZERO_WIDTH)
    text = "".join(ch if ch == "\n" or unicodedata.category(ch)[0] != "C" else " " for ch in text)
    text = normalize_unicode(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def strip_page_numbers(text: str) -> str:
    lines = [line for line in text.split("\n") if not any(p.match(line) for p in PAGE_NUMBER_PATTERNS)]
    return "\n".join(lines)


def strip_repeated_lines(text: str, *, min_repeats: int = 3, max_length: int = 30) -> str:
    """删除在多页/多段中反复出现的短行，例如页眉、页脚、公司名。

    只删除“短且高频”的行，避免误删正常正文。单行文档不会触发。
    """
    lines = text.split("\n")
    candidates = [
        line.strip() for line in lines
        if line.strip() and len(line.strip()) <= max_length
    ]
    counts = Counter(candidates)
    boilerplate = {line for line, count in counts.items() if count >= min_repeats}
    if not boilerplate:
        return text
    kept = [line for line in lines if line.strip() not in boilerplate]
    return "\n".join(kept)


def clean_document_text(text: str, *, remove_repeated_lines: bool = True) -> str:
    text = clean_text(text)
    text = strip_page_numbers(text)
    if remove_repeated_lines:
        text = strip_repeated_lines(text)
    return clean_text(text)
