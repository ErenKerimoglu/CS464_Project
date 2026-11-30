"""Build CS464_Group10_Progress_Report.pdf from progress_report.html.

The HTML holds three parts (title page, contents, body) between <!--PART:name--> and <!--END-->.
Each part is printed separately with headless Chrome so that, as in a LaTeX article, the title page
has no page number, the contents page is numbered i, ii, ... and the body starts again at 1.
The contents (with page numbers) is generated from the body headings and written back into the HTML.

Usage:  python build_pdf.py
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
SRC = HERE / "progress_report.html"
OUT = HERE / "CS464_Group10_Progress_Report.pdf"
CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome",
    "chromium",
]

PART_RE = re.compile(r"<!--PART:(\w+)-->(.*?)<!--END-->", re.S)
HEAD_RE = re.compile(r"<h([23]) id=\"([^\"]+)\"[^>]*>(?:<span class=\"num\">([^<]+)</span>)?(.*?)</h\1>", re.S)
TOC_RE = re.compile(r"(<div class=\"toc\" id=\"toc\">)(.*?)(</div>\n</div>)", re.S)


def chrome() -> str:
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    raise SystemExit("Chrome/Edge not found")


def split(src: str) -> tuple[str, dict[str, str], str]:
    head = src[: src.index("<body>") + len("<body>")]
    parts = {m.group(1): m.group(2) for m in PART_RE.finditer(src)}
    tail = src[src.rindex("<!--END-->") + len("<!--END-->"):]  # caption script + </body></html>
    return head, parts, tail


def render(head: str, body: str, tail: str, name: str, outdir: Path) -> Path:
    tmp_html = HERE / f"_part_{name}.html"  # next to figures/ so relative image paths resolve
    tmp_html.write_text(head + body + tail, encoding="utf-8")
    pdf = outdir / f"{name}.pdf"
    try:
        subprocess.run(
            [chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             "--virtual-time-budget=5000", f"--print-to-pdf={pdf}", tmp_html.as_uri()],
            check=True, capture_output=True, timeout=180,
        )
    finally:
        tmp_html.unlink(missing_ok=True)
    return pdf


def norm(s: str) -> str:
    return re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", s))).lower()


def find_pages(pdf: Path, headings: list[tuple[int, str, str, str]]) -> list[int]:
    lines_per_page = [[norm(l) for l in (p.extract_text() or "").splitlines()] for p in PdfReader(pdf).pages]
    pages, start = [], 0
    for _, _, num, title in headings:
        key = norm(num + title)
        for i in range(start, len(lines_per_page)):
            if any(l.startswith(key) for l in lines_per_page[i]):
                pages.append(i + 1)
                start = i
                break
        else:
            raise SystemExit(f"heading not found in PDF: {num} {title}")
    return pages


def toc_html(headings, pages) -> str:
    rows = []
    for (level, _hid, num, title), pg in zip(headings, pages, strict=True):
        cls = "l1" if level == 2 else "l2"
        rows.append(
            f'<div class="e {cls}"><span class="no">{num}</span><span class="t">{title.strip()}</span>'
            f'<span class="dots">{". " * 120}</span><span class="pg">{pg}</span></div>'
        )
    return "\n    " + "\n    ".join(rows) + "\n  "


def main() -> None:
    src = SRC.read_text(encoding="utf-8")
    head, parts, tail = split(src)
    headings = [(int(m.group(1)), m.group(2), (m.group(3) or "").strip(), m.group(4))
                for m in HEAD_RE.finditer(parts["body"])]

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        body_pdf = render(head, parts["body"], tail, "body", out)
        pages = find_pages(body_pdf, headings)

        src = TOC_RE.sub(lambda m: m.group(1) + toc_html(headings, pages) + m.group(3), src, count=1)
        SRC.write_text(src, encoding="utf-8")
        head, parts, tail = split(src)

        title_pdf = render(head, parts["title"], tail, "title", out)
        toc_pdf = render(head, parts["toc"], tail, "toc", out)

        writer = PdfWriter()
        for f in (title_pdf, toc_pdf, body_pdf):
            writer.append(str(f))
        offset = len(PdfReader(title_pdf).pages) + len(PdfReader(toc_pdf).pages)
        writer.add_outline_item("Contents", len(PdfReader(title_pdf).pages))
        parent = None
        for (level, _, num, title), pg in zip(headings, pages, strict=True):
            label = f"{num} {norm_title(title)}".strip()
            if level == 2:
                parent = writer.add_outline_item(label, offset + pg - 1)
            else:
                writer.add_outline_item(label, offset + pg - 1, parent=parent)
        writer.add_metadata({"/Title": "CS464 Group 10 – Progress Report", "/Author": "CS464 Group 10"})
        out_path = OUT
        try:
            fh = out_path.open("wb")
        except PermissionError:  # the old PDF is open in a viewer
            out_path = OUT.with_name(OUT.stem + "_new.pdf")
            fh = out_path.open("wb")
        with fh:
            writer.write(fh)
    print(f"wrote {out_path.name}: {len(PdfReader(out_path).pages)} pages; body headings on pages {pages}")


def norm_title(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


if __name__ == "__main__":
    main()
