r"""
Render the IEEE paper from paper_content.py into two formats:

  ieee_paper.tex   IEEEtran source, for Overleaf or a local LaTeX install
  ieee_paper.docx  two-column Word approximation, readable without LaTeX

Both come from the same content module, so they cannot disagree.

Run with the documentation environment (from this folder):
    ..\.venv-docs\Scripts\python.exe build_paper.py
"""

from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import paper_content as C  # noqa: E402

TEX_PATH = HERE / "ieee_paper.tex"
DOCX_PATH = HERE / "ieee_paper.docx"

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII"]


# ---------------------------------------------------------------------------
# Inline markup:  **bold**  *italic*  `code`
# ---------------------------------------------------------------------------
INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", re.S)

LATEX_ESCAPES = {
    # LaTeX's own special characters.
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "<": r"\textless{}", ">": r"\textgreater{}",
    # Unicode that inputenc does not define, or that typesets better as a
    # LaTeX command. Without these the document fails to compile with
    # "Unicode character ... not set up for use with LaTeX".
    "\u2009": r"\,",
    "\u2212": r"$-$",
    "\u2013": r"--",
    "\u2014": r"---",
    "\u201c": r"``",
    "\u201d": r"\'\'",
    "\u2018": r"`",
    "\u2019": r"\'",
    "\u00d7": r"$\times$",
    "\u00b1": r"$\pm$",
    "\u2265": r"$\ge$",
    "\u2264": r"$\le$",
    "\u2026": r"\ldots{}",
}


def tex_escape(text: str) -> str:
    out = []
    for ch in text:
        out.append(LATEX_ESCAPES.get(ch, ch))
    return "".join(out)


def tex_inline(text: str) -> str:
    """Escape for LaTeX, then apply the inline markup."""
    parts = []
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            parts.append(r"\textbf{" + tex_escape(part[2:-2]) + "}")
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            parts.append(r"\texttt{" + tex_escape(part[1:-1]) + "}")
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            parts.append(r"\emph{" + tex_escape(part[1:-1]) + "}")
        else:
            parts.append(tex_escape(part))
    return "".join(parts)


def plain(text: str) -> str:
    """Strip the inline markup and render LaTeX-style dashes, for Word."""
    text = re.sub(r"\*\*|\*|`", "", text)
    return text.replace("--", "\u2013")


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------
def build_tex() -> str:
    L = []
    add = L.append

    add(r"% IEEE conference paper. Compile with pdflatex (Overleaf: set the")
    add(r"% compiler to pdfLaTeX). Requires the IEEEtran class, which is")
    add(r"% included in TeX Live, MiKTeX and Overleaf by default.")
    add(r"\documentclass[conference]{IEEEtran}")
    add(r"\IEEEoverridecommandlockouts")
    add(r"\usepackage{cite}")
    add(r"\usepackage{amsmath,amssymb}")
    add(r"\usepackage{graphicx}")
    add(r"\usepackage{booktabs}")
    add(r"\usepackage[T1]{fontenc}")
    add(r"\usepackage[utf8]{inputenc}")
    add(r"\usepackage{textcomp}")
    add(r"\usepackage{url}")
    add(r"\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em"
        r"T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}")
    add("")
    add(r"\begin{document}")
    add("")
    add(r"\title{" + tex_escape(C.TITLE) + r"}")
    add("")

    # Authors: IEEEtran author block
    names = []
    for a in C.AUTHORS:
        lines = [a["dept"]] + C.AFFILIATION_LINES + [a["email"]]
        names.append(
            r"\IEEEauthorblockN{" + tex_escape(a["name"]) + r"}" + "\n"
            + r"\IEEEauthorblockA{"
            + r"\\".join(tex_escape(x) for x in lines) + r"}"
        )
    add(r"\author{" + "\n\\and\n".join(names) + "\n}")
    add("")
    add(r"\maketitle")
    add("")
    add(r"\begin{abstract}")
    add(tex_inline(C.ABSTRACT))
    add(r"\end{abstract}")
    add("")
    add(r"\begin{IEEEkeywords}")
    add(tex_escape(C.KEYWORDS))
    add(r"\end{IEEEkeywords}")
    add("")

    for title, blocks in C.SECTIONS:
        add(r"\section{" + tex_escape(title) + r"}")
        for kind, payload in blocks:
            if kind == "p":
                add(tex_inline(payload))
                add("")
            elif kind == "h":
                add(r"\subsection{" + tex_escape(payload) + r"}")
            elif kind == "eq":
                add(r"\begin{equation}")
                add(payload["tex"])
                add(r"\end{equation}")
                add("")
            elif kind == "table":
                add(tex_table(payload))
                add("")
            elif kind == "figure":
                add(tex_figure(payload))
                add("")
        add("")

    add(r"\begin{thebibliography}{00}")
    for ref in C.REFERENCES:
        add(r"\bibitem{b" + str(C.REFERENCES.index(ref) + 1) + "} "
            + tex_escape(ref))
    add(r"\end{thebibliography}")
    add("")
    add(r"\end{document}")
    return "\n".join(L) + "\n"


def tex_figure(f: dict) -> str:
    """A float: figure* spans both columns, figure sits in one."""
    env = "figure*" if f.get("wide") else "figure"
    width = r"\textwidth" if f.get("wide") else r"\columnwidth"
    return "\n".join([
        r"\begin{" + env + r"}[!t]",
        r"\centering",
        r"\includegraphics[width=" + width + r"]{figures/" + f["file"] + r".pdf}",
        r"\caption{" + tex_inline(f["caption"]) + r"}",
        r"\label{" + f["label"] + r"}",
        r"\end{" + env + r"}",
    ])


def tex_table(t: dict) -> str:
    cols = t["align"]
    L = [r"\begin{table}[!t]", r"\caption{" + tex_inline(t["caption"]) + r"}",
         r"\label{" + t["label"] + r"}", r"\centering",
         r"\begin{tabular}{" + cols + r"}", r"\toprule"]
    L.append(" & ".join(r"\textbf{" + tex_escape(c) + "}" if c else ""
                        for c in t["columns"]) + r" \\")
    L.append(r"\midrule")
    for row in t["rows"]:
        L.append(" & ".join(tex_inline(c) for c in row) + r" \\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    if t.get("note"):
        L.append(r"\\[2pt]{\footnotesize " + tex_inline(t["note"]) + r"}")
    L.append(r"\end{table}")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------
def build_docx() -> None:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for attr, val in (("top_margin", 0.75), ("bottom_margin", 1.0),
                      ("left_margin", 0.62), ("right_margin", 0.62)):
        setattr(sec, attr, Inches(val))

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.5)
    pf = normal.paragraph_format
    pf.space_after = Pt(0)
    pf.line_spacing = 1.0
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def set_columns(section, n):
        cols = section._sectPr.xpath("./w:cols")[0]
        cols.set(qn("w:num"), str(n))
        cols.set(qn("w:space"), "180")
        cols.set(qn("w:equalWidth"), "1")

    # --- single-column banner: title, authors, abstract -------------------
    set_columns(sec, 1)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(plain(C.TITLE))
    r.font.size = Pt(20)
    r.font.name = "Times New Roman"

    # Authors sit side by side, one column each, as IEEEtran lays them out.
    # A borderless table is the only way to get real columns inside the
    # single-column banner of a Word document.
    atab = doc.add_table(rows=1, cols=len(C.AUTHORS))
    atab.autofit = True
    for cell, a in zip(atab.rows[0].cells, C.AUTHORS):
        cell.text = ""
        first = True
        for line, size, italic in (
                [(a["name"], 11, False)]
                + [(a["dept"], 9, True)]
                + [(x, 9, True) for x in C.AFFILIATION_LINES]
                + [(a["email"], 9, True)]):
            para_ = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            para_.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para_.paragraph_format.space_after = Pt(0)
            run = para_.add_run(line)
            run.font.size = Pt(size)
            run.italic = italic
    for row in atab.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            borders = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right"):
                el = OxmlElement("w:" + edge)
                el.set(qn("w:val"), "nil")
                borders.append(el)
            tcPr.append(borders)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # --- two columns from here ---------------------------------------------
    body = doc.add_section(WD_SECTION.CONTINUOUS)
    for attr, val in (("top_margin", 0.75), ("bottom_margin", 1.0),
                      ("left_margin", 0.62), ("right_margin", 0.62)):
        setattr(body, attr, Inches(val))
    set_columns(body, 2)

    def para(text, *, size=9.5, bold=False, italic=False, first_line=True,
             space_before=0, space_after=0, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        if first_line:
            p.paragraph_format.first_line_indent = Inches(0.17)
        for part in INLINE.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                run = p.add_run(part[2:-2]); run.bold = True
            elif part.startswith("`") and part.endswith("`") and len(part) > 2:
                run = p.add_run(part[1:-1]); run.font.name = "Consolas"
                run.font.size = Pt(size - 1)
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                run = p.add_run(part[1:-1]); run.italic = True
            else:
                run = p.add_run(part)
            if run.font.size is None:
                run.font.size = Pt(size)
            run.bold = run.bold or bold
            run.italic = run.italic or italic
        return p

    para("Abstract\u2014" + plain(C.ABSTRACT), bold=False, first_line=False)
    doc.paragraphs[-1].runs[0].bold = True
    para("Index Terms\u2014" + C.KEYWORDS, italic=True, first_line=False,
         space_before=5, space_after=8)

    for n, (title, blocks) in enumerate(C.SECTIONS, start=1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        # Without this the heading can be left stranded at the foot of a
        # column while its text starts in the next one.
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{ROMAN[n]}.  {title.upper()}")
        r.font.size = Pt(10)
        r.bold = True

        sub = 0
        for kind, payload in blocks:
            if kind == "p":
                para(payload, space_after=3)
            elif kind == "h":
                sub += 1
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(f"{chr(64 + sub)}. {payload}")
                r.font.size = Pt(9.5)
                r.italic = True
                r.bold = True
            elif kind == "eq":
                para(payload["text"], first_line=False, italic=True,
                     align=WD_ALIGN_PARAGRAPH.CENTER,
                     space_before=5, space_after=5)
            elif kind == "table":
                docx_table(doc, payload, n)
            elif kind == "figure":
                docx_figure(doc, payload)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("REFERENCES"); r.bold = True; r.font.size = Pt(10)
    for i, ref in enumerate(C.REFERENCES, start=1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.first_line_indent = Inches(-0.18)
        r = p.add_run(f"[{i}] {ref}")
        r.font.size = Pt(8)

    doc.save(DOCX_PATH)


FIGURE_COUNTER = {"n": 0}


def docx_figure(doc, f: dict) -> None:
    """Place the PNG at column width with an IEEE-style numbered caption."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    png = HERE / "figures" / (f["file"] + ".png")
    if not png.exists():
        return
    FIGURE_COUNTER["n"] += 1

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    # Word two-column layout has no float spanning, so a wide figure is
    # placed at column width as well; the LaTeX build spans it properly.
    p.add_run().add_picture(str(png), width=Inches(3.3))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap.paragraph_format.space_after = Pt(6)
    r = cap.add_run("Fig. %d.  " % FIGURE_COUNTER["n"])
    r.bold = True
    r.font.size = Pt(8)
    r2 = cap.add_run(plain(f["caption"]))
    r2.font.size = Pt(8)


TABLE_COUNTER = {"n": 0}


def docx_table(doc, t: dict, section_no: int) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    TABLE_COUNTER["n"] += 1
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(3)
    r = cap.add_run(f"TABLE {ROMAN[TABLE_COUNTER['n']]}")
    r.bold = True; r.font.size = Pt(8)
    cap2 = doc.add_paragraph()
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap2.paragraph_format.space_after = Pt(3)
    r = cap2.add_run(plain(t["caption"]))
    r.font.size = Pt(8)

    tbl = doc.add_table(rows=1, cols=len(t["columns"]))
    tbl.style = "Table Grid"
    tbl.autofit = True
    for c, name in enumerate(t["columns"]):
        cell = tbl.rows[0].cells[c]
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = (WD_ALIGN_PARAGRAPH.RIGHT
                       if t["align"][c] == "r" else WD_ALIGN_PARAGRAPH.LEFT)
        run = p.add_run(name)
        run.bold = True
        run.font.size = Pt(7.5)
    for row in t["rows"]:
        cells = tbl.add_row().cells
        for c, val in enumerate(row):
            cells[c].text = ""
            p = cells[c].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = (WD_ALIGN_PARAGRAPH.RIGHT
                           if t["align"][c] == "r" else WD_ALIGN_PARAGRAPH.LEFT)
            txt = val
            bold = txt.startswith("**") and txt.endswith("**")
            run = p.add_run(plain(txt))
            run.bold = bold
            run.font.size = Pt(7.5)
    if t.get("note"):
        n = doc.add_paragraph()
        n.paragraph_format.space_after = Pt(4)
        r = n.add_run(plain(t["note"]))
        r.font.size = Pt(7)
        r.italic = True


if __name__ == "__main__":
    tex = build_tex()
    io.open(TEX_PATH, "w", encoding="utf-8", newline="").write(tex)
    words = len(re.findall(r"\b\w+\b", " ".join(
        plain(p) for _, bl in C.SECTIONS for k, p in bl if k == "p")))
    print(f"Wrote {TEX_PATH.name}  ({len(tex):,} chars)")
    build_docx()
    print(f"Wrote {DOCX_PATH.name}  "
          f"({DOCX_PATH.stat().st_size / 1024:.0f} KB)")
    print(f"Body prose: ~{words:,} words, {len(C.SECTIONS)} sections, "
          f"{TABLE_COUNTER['n']} tables, {len(C.REFERENCES)} references")
