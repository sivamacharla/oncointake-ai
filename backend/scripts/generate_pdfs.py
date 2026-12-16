"""Render the synthetic pathology reports in data/synthetic/pdf_sources to PDF.

Usage (from backend/):  python scripts/generate_pdfs.py
A line "<<PAGE BREAK>>" starts a new page, so multi-page extraction and page numbers are exercised.
"""
from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

DATA = Path(__file__).resolve().parent.parent / "data" / "synthetic"


def render(source: Path, target: Path) -> int:
    pdf = FPDF(format="Letter")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_creator("OncoIntake AI synthetic data generator")
    pdf.set_title(f"Synthetic record {source.stem} (fictional)")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10.5)
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.strip() == "<<PAGE BREAK>>":
            pdf.add_page()
            continue
        if line.strip() == "":
            pdf.ln(3)
            continue
        is_header = line.isupper() and line.rstrip().endswith(":")
        pdf.set_font("Helvetica", style="B" if is_header else "", size=10.5)
        pdf.multi_cell(0, 5.5, line, new_x="LMARGIN", new_y="NEXT")
    target.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(target))
    return pdf.page_no()


def main() -> None:
    for source in sorted((DATA / "pdf_sources").glob("*/*.txt")):
        target = DATA / "patients" / source.parent.name / f"{source.stem}.pdf"
        pages = render(source, target)
        print(f"{target.relative_to(DATA)}  ({pages} page{'s' if pages > 1 else ''})")


if __name__ == "__main__":
    main()
