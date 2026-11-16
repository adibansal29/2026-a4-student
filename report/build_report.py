"""Render report/report_final.md to report.pdf (repo root, where make_submission.py looks for it).

  python report/build_report.py

Needs the `markdown` and `pypdf` packages (the system Python has both) and Microsoft Edge, which prints the
HTML to PDF headlessly. Prints the page count: the handout allows at most 2 pages.
"""

import os
import subprocess

import markdown
import pypdf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 1.6cm 1.8cm; }
body { font-family: "Times New Roman", serif; font-size: 10.5pt; line-height: 1.3; }
h1 { font-size: 14pt; margin: 0 0 2pt; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt; }
p, ul { margin: 3pt 0; }
li { margin: 1pt 0; }
table { border-collapse: collapse; margin: 4pt 0; font-size: 9.5pt; }
th, td { border: 1px solid #888; padding: 1.5pt 5pt; text-align: center; }
td:first-child, th:first-child { text-align: left; }
code { font-family: Consolas, monospace; font-size: 9pt; }
blockquote { display: none; }
"""


def main():
    with open(os.path.join(HERE, "report_final.md"), encoding="utf-8") as f:
        body = markdown.markdown(f.read(), extensions=["tables"])
    html_path = os.path.join(HERE, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
                f"<body>{body}</body></html>")
    pdf_path = os.path.join(ROOT, "report.pdf")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", "file:///" + html_path.replace("\\", "/")],
                   check=True, capture_output=True, timeout=120)
    pages = len(pypdf.PdfReader(pdf_path).pages)
    print(f"wrote {pdf_path}: {pages} page(s){'' if pages <= 2 else '  -- OVER THE 2-PAGE LIMIT'}")


if __name__ == "__main__":
    main()
