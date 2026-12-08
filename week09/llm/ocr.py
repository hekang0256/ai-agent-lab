"""OCR 的最小抽象：扫描版 PDF / 图片没有文本层时才启用。

本周不要求把 OCR 做成生产级，而是理解三件事：
1. 先判断“有没有文本层”，不要对正常 PDF 盲目 OCR；
2. OCR 只是把像素转成文本，之后仍然要走清洗、分块、元数据；
3. OCR 结果一定不完美，需要保留置信度/来源并在评估中单独统计。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass
class OCRResult:
    text: str
    provider: str
    confidence: float | None = None


class OCRBackend(Protocol):
    name: str

    def image_to_text(self, image_bytes: bytes) -> OCRResult: ...


class NoopOCR:
    name = "none"

    def image_to_text(self, image_bytes: bytes) -> OCRResult:
        raise RuntimeError(
            "检测到扫描件但没有可用 OCR 后端。请安装 Tesseract 并设置 OCR_PROVIDER=tesseract，"
            "或在测试中使用 MockOCR。"
        )


class MockOCR:
    """测试用：按预置映射返回文本，保证离线可重复。"""

    name = "mock"

    def __init__(self, mapping: dict[bytes, str] | None = None, default: str = ""):
        self.mapping = mapping or {}
        self.default = default
        self.calls = 0

    def image_to_text(self, image_bytes: bytes) -> OCRResult:
        self.calls += 1
        return OCRResult(text=self.mapping.get(image_bytes, self.default), provider=self.name, confidence=0.99)


class TesseractOCR:
    """可选真实后端；pytesseract / Pillow 未安装时给出明确错误。"""

    name = "tesseract"

    def __init__(self, languages: str | None = None):
        self.languages = languages or os.getenv("OCR_LANGUAGES", "chi_sim+eng")

    def image_to_text(self, image_bytes: bytes) -> OCRResult:
        try:
            import io

            import pytesseract
            from PIL import Image
        except ImportError as error:  # pragma: no cover - 依赖本机环境
            raise RuntimeError("使用 tesseract OCR 需要安装 pytesseract 与 Pillow") from error
        image = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(image, lang=self.languages)
        return OCRResult(text=text, provider=self.name)


def get_ocr_backend(provider: str | None = None) -> OCRBackend:
    provider = (provider or os.getenv("OCR_PROVIDER", "none")).lower()
    if provider == "tesseract":
        return TesseractOCR()
    if provider == "mock":
        return MockOCR()
    return NoopOCR()
