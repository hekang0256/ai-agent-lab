"""生成真实的 Word / Excel / PowerPoint / PDF 样本，供解析实验与测试使用。"""
from __future__ import annotations

import io
from pathlib import Path


def build_docx(path: str | Path) -> Path:
    from docx import Document

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    document.add_heading("差旅报销细则", level=1)
    document.add_paragraph("员工出差前需提交差旅申请，注明目的地与预算。")
    document.add_heading("住宿标准", level=2)
    document.add_paragraph("一线城市每晚不超过600元，其他城市不超过400元。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "城市级别"
    table.cell(0, 1).text = "住宿上限"
    table.cell(1, 0).text = "一线"
    table.cell(1, 1).text = "600元"
    document.save(str(path))
    return path


def build_xlsx(path: str | Path) -> Path:
    from openpyxl import Workbook

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "预算表"
    sheet.append(["项目", "预算上限", "负责人"])
    sheet.append(["Apollo", "500万", "Alice"])
    sheet.append(["Titan", "300万", "Bob"])
    sheet2 = workbook.create_sheet("供应商")
    sheet2.append(["供应商", "评级"])
    sheet2.append(["星云科技", "A"])
    workbook.save(str(path))
    return path


def build_pptx(path: str | Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Widget 产品路线图"
    slide.placeholders[1].text = "Q1 权限升级\nQ2 智能分析助手\nQ3 私有化部署"
    table_slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    table_slide.shapes.title.text = "里程碑"
    table = table_slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(6), Inches(1.2)).table
    table.cell(0, 0).text = "时间"
    table.cell(0, 1).text = "目标"
    table.cell(1, 0).text = "3月"
    table.cell(1, 1).text = "权限 Beta"
    presentation.save(str(path))
    return path


def _register_cjk_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    name = "STSong-Light"
    try:
        pdfmetrics.getFont(name)
    except Exception:
        pdfmetrics.registerFont(UnicodeCIDFont(name))
    return name


def build_pdf(path: str | Path) -> Path:
    from reportlab.pdfgen import canvas

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    font = _register_cjk_font()
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.setFont(font, 14)
    pdf.drawString(72, 760, "信息安全规范：远程访问内网必须使用公司 VPN。")
    pdf.drawString(72, 730, "密码每90天更换一次，并启用多因素认证。")
    pdf.showPage()
    pdf.setFont(font, 14)
    pdf.drawString(72, 760, "第二页：发现数据泄露应在24小时内上报。")
    pdf.showPage()
    pdf.save()
    path.write_bytes(buffer.getvalue())
    return path


def build_scanned_pdf(path: str | Path) -> Path:
    from PIL import Image, ImageDraw
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (600, 200), "white")
    ImageDraw.Draw(image).text((20, 80), "SCANNED POLICY PAGE", fill="black")
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawImage(ImageReader(image_buffer), 72, 600, width=420, height=140)
    pdf.showPage()
    pdf.save()
    path.write_bytes(buffer.getvalue())
    return path


def build_all_samples(directory: str | Path) -> dict[str, Path]:
    directory = Path(directory)
    return {
        "docx": build_docx(directory / "sample_policy.docx"),
        "xlsx": build_xlsx(directory / "sample_budget.xlsx"),
        "pptx": build_pptx(directory / "sample_roadmap.pptx"),
        "pdf": build_pdf(directory / "sample_security.pdf"),
        "scanned_pdf": build_scanned_pdf(directory / "sample_scanned.pdf"),
    }
