# IEEE Paper

A conference-format paper condensed from the full project report.

| File | What it is |
|---|---|
| `ieee_paper.tex` | **IEEEtran LaTeX source.** The authoritative version. |
| `ieee_paper.docx` | Two-column Word approximation, readable without LaTeX. |
| `ieee_paper.pdf` | PDF of the Word version. |
| `paper_content.py` | The paper's text, as structured data. **Edit here.** |
| `build_paper.py` | Renders `paper_content.py` into both the `.tex` and the `.docx`. |

## Why there are two builds

The `.tex` and the `.docx` are generated from the same `paper_content.py`, so
they cannot drift apart. Edit the content module, re-run the builder, and both
formats update together:

```powershell
cd "C:\Users\kagga\OneDrive\Documents\Desktop\ML\FINAL_PAPER"; ..\.venv-docs\Scripts\python.exe build_paper.py
```

To refresh the PDF afterwards, open `ieee_paper.docx` in Word and export, or
compile the `.tex`.

## Compiling the LaTeX

There is no LaTeX toolchain on this machine, so **the `.tex` has not been
compiled** — it has only been checked structurally (balanced environments and
braces, consistent table columns, no Unicode that `inputenc` would reject).
Expect to fix small things on the first real compile.

Easiest route is Overleaf:

1. Go to overleaf.com, create a blank project.
2. Upload `ieee_paper.tex`.
3. Set the compiler to **pdfLaTeX** (Menu → Compiler).
4. Compile. IEEEtran ships with Overleaf, so no extra files are needed.

Locally, with TeX Live or MiKTeX installed:

```powershell
pdflatex ieee_paper.tex; pdflatex ieee_paper.tex
```

Run it twice so the references resolve.

## Length

The Word rendering is 10 pages. IEEEtran is considerably denser, so the
compiled LaTeX should come out near 6–7 pages. If you need to hit a strict
6-page limit, the quickest cuts without losing the argument are Table II
(the classifier grid, which the text already summarises) and the second half
of Section VIII.

## What is in it

Ten sections: introduction, related work, dataset and problem formulation,
method, experimental setup, results, the selection-bias audit, discussion,
limitations, conclusion. Seven tables, ten references, no figures.

Every quantitative claim was checked against the project's own result files
before release — 24 headline figures, all matching.

## Note on the audit section

Section VII reports that the feature-pruning cut-off was originally chosen
with the test deployment visible, and what the leakage-controlled re-run did
and did not repair. That section is the honest core of the paper and should
not be softened. Reviewers tend to respond better to a stated and bounded
flaw than to a clean story with an unexplained gap.
