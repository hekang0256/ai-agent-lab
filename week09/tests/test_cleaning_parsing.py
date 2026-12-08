import pytest

from llm.chunking import CHUNK_STRATEGIES, chunk_document
from llm.cleaning import clean_document_text, clean_text, strip_page_numbers, strip_repeated_lines
from llm.document import parse_document
from llm.ocr import MockOCR
from scripts.sample_files import build_all_samples


def test_clean_text_removes_zero_width_and_extra_blank_lines():
    raw = "标题\u200b\n\n\n\n正文，包括全角标点。"
    cleaned = clean_text(raw)
    assert "\u200b" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "，" in cleaned  # 不能把中文标点 NFKC 成 ASCII


def test_strip_repeated_lines_removes_boilerplate():
    raw = "\n".join(["ACME 内网资料", "正文一", "ACME 内网资料", "正文二", "ACME 内网资料", "正文三"])
    cleaned = strip_repeated_lines(raw, min_repeats=3)
    assert "ACME 内网资料" not in cleaned
    assert "正文一" in cleaned


def test_strip_page_numbers():
    raw = "第 1 页\n正文\nPage 2 of 3\n--- 3 ---\n结尾"
    cleaned = strip_page_numbers(raw)
    assert "正文" in cleaned and "结尾" in cleaned
    assert "第 1 页" not in cleaned
    assert "Page 2 of 3" not in cleaned


def test_clean_document_text_combines_steps():
    raw = "ACME 内网资料\n第 1 页\n正文第一段。\u200b\n\n\nACME 内网资料\n第 2 页\n正文第二段。\nACME 内网资料"
    cleaned = clean_document_text(raw)
    assert "ACME 内网资料" not in cleaned
    assert "第 1 页" not in cleaned
    assert "正文第一段。" in cleaned and "正文第二段。" in cleaned


def test_parse_real_docx_xlsx_pptx_pdf(tmp_path):
    samples = build_all_samples(tmp_path)
    docx_docs = parse_document(samples["docx"])
    xlsx_docs = parse_document(samples["xlsx"])
    pptx_docs = parse_document(samples["pptx"])
    pdf_docs = parse_document(samples["pdf"])

    assert any("600元" in document.text for document in docx_docs)
    assert {document.metadata["sheet"] for document in xlsx_docs} == {"预算表", "供应商"}
    assert len(pptx_docs) == 2 and all(document.metadata["slide"] for document in pptx_docs)
    assert len(pdf_docs) == 2
    assert all(document.metadata["text_layer"] for document in pdf_docs)
    assert all(not document.metadata["ocr"] for document in pdf_docs)


def test_scanned_pdf_routes_to_ocr(tmp_path):
    samples = build_all_samples(tmp_path)
    ocr = MockOCR(default="扫描件 OCR 文本：远程访问必须使用 VPN。")
    documents = parse_document(samples["scanned_pdf"], ocr_backend=ocr)
    assert len(documents) == 1
    assert documents[0].metadata["ocr"] is True
    assert documents[0].metadata["text_layer"] is False
    assert "VPN" in documents[0].text
    assert ocr.calls == 1


def test_unsupported_suffix(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_document(path)


def test_chunk_strategies_are_deterministic():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    document = parse_document(root / "data" / "corpus" / "acme" / "policies" / "expense.md")[0]
    for strategy in CHUNK_STRATEGIES:
        first = chunk_document(document, chunk_size=120, overlap=20, strategy=strategy)
        second = chunk_document(document, chunk_size=120, overlap=20, strategy=strategy)
        assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
        assert first
        assert all(chunk.metadata["chunk_strategy"] == strategy for chunk in first)
        assert all(len(chunk.text) <= 120 for chunk in first)


def test_invalid_chunk_parameters():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    document = parse_document(root / "data" / "corpus" / "acme" / "policies" / "leave.md")[0]
    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=0)
    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_document(document, strategy="unknown")
