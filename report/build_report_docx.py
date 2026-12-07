r"""
Build FINAL_PROJECT_REPORT.docx from FINAL_PROJECT_REPORT.md.

A deliberately small Markdown subset is supported, matching exactly what the
report uses: ATX headings, paragraphs, bullet and numbered lists, pipe tables,
block quotes, fenced code blocks, horizontal rules, and inline
**bold** / *italic* / `code`.  Display equations written as `$$...$$` are
emitted as centred italic lines.

Run with the documentation environment (from this folder):
    ..\.venv-docs\Scripts\python.exe build_report_docx.py
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = HERE / "FINAL_PROJECT_REPORT.md"
DST = HERE / "FINAL_PROJECT_REPORT.docx"

BODY_FONT = "Calibri"
MONO_FONT = "Consolas"
ACCENT = RGBColor(0x2B, 0x4A, 0x6F)
MUTED = RGBColor(0x55, 0x5D, 0x6B)
RULE = RGBColor(0xC9, 0xCF, 0xD8)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def shade(cell, hex_fill: str) -> None:
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:fill"), hex_fill)
    cell._tc.get_or_add_tcPr().append(el)


INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", re.S)


def add_runs(paragraph, text: str, *, size=10.5, color=None, italic=False):
    """Render inline markdown into runs on an existing paragraph."""
    text = text.replace("\u00a0", " ")
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.font.name = MONO_FONT
            run.font.size = Pt(size - 1)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        else:
            run = paragraph.add_run(part)
        if run.font.name is None:
            run.font.name = BODY_FONT
        if run.font.size is None:
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color
        if italic:
            run.italic = True
    return paragraph


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


# ---------------------------------------------------------------------------
# document setup
# ---------------------------------------------------------------------------
def build() -> None:
    doc = Document()

    section = doc.sections[0]
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.1)
    section.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, color, before, after in (
        ("Heading 1", 17, ACCENT, 20, 8),
        ("Heading 2", 13.5, ACCENT, 14, 6),
        ("Heading 3", 11.5, ACCENT, 11, 5),
    ):
        st = doc.styles[name]
        st.font.name = BODY_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True

    # page-number footer
    footer_p = section.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer_p._p.append(fld)
    for run in footer_p.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = MUTED

    lines = SRC.read_text(encoding="utf-8").split("\n")
    i = 0
    n = len(lines)
    in_title_block = True

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # ---- fenced code --------------------------------------------------
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            table = doc.add_table(rows=1, cols=1)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = table.cell(0, 0)
            shade(cell, "F4F6F9")
            cell.paragraphs[0].text = ""
            for k, code_line in enumerate(buf):
                para = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1.0
                run = para.add_run(code_line)
                run.font.name = MONO_FONT
                run.font.size = Pt(8.5)
            doc.add_paragraph()
            continue

        # ---- tables ---------------------------------------------------------
        if stripped.startswith("|") and i + 1 < n and re.match(
            r"^\|[\s:\-|]+\|$", lines[i + 1].strip()
        ):
            header = split_row(stripped)
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i].strip()))
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for c, text in enumerate(header):
                cell = table.rows[0].cells[c]
                cell.text = ""
                para = cell.paragraphs[0]
                para.paragraph_format.space_after = Pt(2)
                add_runs(para, f"**{text.strip('*')}**" if text else "", size=9.5)
                shade(cell, "E8EDF4")
            for r, row in enumerate(rows):
                cells = table.add_row().cells
                for c, text in enumerate(row[: len(header)]):
                    cells[c].text = ""
                    para = cells[c].paragraphs[0]
                    para.paragraph_format.space_after = Pt(2)
                    add_runs(para, text, size=9.5)
                if r % 2 == 1:
                    for cell in cells:
                        shade(cell, "FAFBFD")
            doc.add_paragraph()
            continue

        # ---- horizontal rule -------------------------------------------------
        if stripped == "---":
            if in_title_block:
                in_title_block = False
            para = doc.add_paragraph()
            para.paragraph_format.space_before = Pt(2)
            para.paragraph_format.space_after = Pt(2)
            pbdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "C9CFD8")
            pbdr.append(bottom)
            para._p.get_or_add_pPr().append(pbdr)
            i += 1
            continue

        # ---- headings ---------------------------------------------------------
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level, text = len(m.group(1)), m.group(2)
            if level == 1 and in_title_block:
                para = doc.add_paragraph()
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.space_before = Pt(60)
                para.paragraph_format.space_after = Pt(16)
                run = para.add_run(text)
                run.bold = True
                run.font.size = Pt(22)
                run.font.color.rgb = ACCENT
            else:
                # '##' are the report's numbered sections -> Heading 1, so
                # Word's navigation pane and a generated TOC are correct.
                doc_level = max(1, min(level - 1, 3))
                para = doc.add_heading(level=doc_level)
                para.text = ""
                add_runs(para, text, size={1: 17, 2: 13.5, 3: 11.5}[doc_level],
                         color=ACCENT)
                for run in para.runs:
                    run.bold = True
            i += 1
            continue

        # ---- blank ------------------------------------------------------------
        if not stripped:
            i += 1
            continue

        # ---- block quote ------------------------------------------------------
        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            table = doc.add_table(rows=1, cols=1)
            cell = table.cell(0, 0)
            shade(cell, "FFF8E8")
            cell.paragraphs[0].text = ""
            add_runs(cell.paragraphs[0], " ".join(x for x in buf if x), size=10)
            doc.add_paragraph()
            continue

        # ---- display equation ---------------------------------------------------
        if stripped.startswith("$$"):
            buf = [stripped]
            while not stripped.endswith("$$") or len(buf[0]) < 5 or (
                len(buf) == 1 and stripped == "$$"
            ):
                i += 1
                if i >= n:
                    break
                stripped = lines[i].strip()
                buf.append(stripped)
            i += 1
            eq = " ".join(buf).strip("$ ").replace("\\", "")
            para = doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_before = Pt(6)
            para.paragraph_format.space_after = Pt(8)
            run = para.add_run(eq)
            run.italic = True
            run.font.name = "Cambria Math"
            run.font.size = Pt(11)
            continue

        # ---- lists ---------------------------------------------------------------
        if re.match(r"^(\d+\.|[-*])\s+", stripped):
            while i < n and re.match(r"^(\d+\.|[-*])\s+", lines[i].strip()):
                text = re.sub(r"^(\d+\.|[-*])\s+", "", lines[i].strip())
                ordered = bool(re.match(r"^\d+\.", lines[i].strip()))
                i += 1
                # continuation lines
                while i < n and re.match(r"^\s+\S", lines[i]) \
                        and not re.match(r"^(\d+\.|[-*])\s+", lines[i].strip()):
                    text += " " + lines[i].strip()
                    i += 1
                para = doc.add_paragraph(
                    style="List Number" if ordered else "List Bullet"
                )
                para.paragraph_format.space_after = Pt(4)
                add_runs(para, text)
            continue

        # ---- paragraph ---------------------------------------------------------
        buf = []
        while i < n and lines[i].strip() and not re.match(
            r"^(#{1,4}\s|\||>|```|---|\$\$|\d+\.\s|[-*]\s)", lines[i].strip()
        ):
            buf.append(lines[i].strip())
            i += 1
        text = " ".join(buf)
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        # caption lines ("**Table 9.** ..." / "**Figure 1.** ...")
        if re.match(r"^\*\*(Table|Figure)\s", text):
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            para.paragraph_format.space_after = Pt(12)
            add_runs(para, text, size=9.5, color=MUTED)
        elif in_title_block:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(para, text, size=12)
        else:
            add_runs(para, text)

    doc.save(DST)
    print(f"Wrote {DST}  ({DST.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
