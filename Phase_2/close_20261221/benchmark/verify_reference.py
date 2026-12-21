"""只读核查参考章节页码、图表编号和原稿结构，在控制台输出，不保存原论文内容。"""
import re
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import pymupdf

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "参考示例_pdf"
DRAFT = ROOT / "Phase_2/第3章_空间网架多荷载静力正演与物理耦合方法_论文初稿.docx"
SAMPLES = (
    # 作者，文件名前缀，章，正文首末页，物理页偏移，图、表数
    ("黄培盛", "空间桁架结构", 3, 24, 32, 15, 7, 6),
    ("黄培盛", "空间桁架结构", 5, 40, 60, 15, 20, 19),
    ("宋立楠", "基于大语言模型", 4, 46, 58, 16, 12, 4),
    ("冯昊龙", "在役混凝土", 4, 38, 46, 20, 4, 1),
    ("冯昊龙", "在役混凝土", 5, 47, 54, 20, 5, 1),
)


def find_ids(text, kind, chapter):
    """核对已人工检查的图表号集合。仅作编号回归，不用正文引文频次替代图表数。"""
    pattern = rf"(?m)^\s*{kind}\s*{chapter}\s*[.-]\s*(\d{{1,3}})"
    return sorted({int(i) for i in re.findall(pattern, text)})


def main():
    for author, name, ch, first, last, offset, figures, tables in SAMPLES:
        pdf, = TEMPLATES.glob(name + "*.pdf")
        parts = []
        with pymupdf.open(pdf) as book:
            for j in range(first, last + 1):
                page = book[j + offset - 1]
                text = page.get_text().strip()
                header = re.sub(r"\s+", "", text.splitlines()[0])
                folio = text.splitlines()[1].strip()
                assert header.startswith(f"第{ch}章"), (name, j, header)
                assert folio == str(j), (name, j, folio)
                parts.append(text)
        for kind, expected in (("图", figures), ("表", tables)):
            ids = find_ids("\n".join(parts), kind, ch)
            assert ids == list(range(1, expected + 1)), (name, kind, ids)
        print(author, ch, f"页{first}-{last}", f"PDF {first+offset}-{last+offset}",
              last - first + 1, f"图{figures} 表{tables}")

    with ZipFile(DRAFT) as part:
        doc = ET.fromstring(part.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    body = doc.find("w:body", ns)
    count = len(body.findall("w:tbl", ns))
    drawings = len(body.findall(".//w:drawing", ns))
    paras = ["".join(t.text or "" for t in p.findall(".//w:t", ns))
             for p in body.findall("w:p", ns)]
    headings = [p for p in paras if re.match(r"^3\.\d+\s+\S", p)]
    eq = [s for s in paras if re.fullmatch(r"\(3-\d+\)", s)]
    assert (count, drawings, len(headings), len(eq)) == (24, 17, 8, 25)
    print("第三章原稿", "节", len(headings), "图", drawings, "表", count, "编号公式", len(eq))


if __name__ == "__main__":
    main()
