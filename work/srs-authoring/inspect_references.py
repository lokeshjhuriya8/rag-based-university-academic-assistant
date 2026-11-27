from __future__ import annotations

from pathlib import Path
from docx import Document
from pypdf import PdfReader


root = Path(r"C:\Users\91966\Documents\Codex\2026-09-16\rag-based-university-academic-assistant-using-2")
template = Path(r"C:\Users\91966\Downloads\SRS Document.docx")
friend_pdf = Path(r"C:\Users\91966\Downloads\Software_Requirements_Specification_Final.pdf")
output = root / "work" / "srs-authoring" / "reference-inspection.txt"

doc = Document(template)
lines: list[str] = []
lines.append(f"Template: {template}")
lines.append(f"Sections: {len(doc.sections)}")
for number, section in enumerate(doc.sections, 1):
    lines.append(
        f"SECTION {number}: page={section.page_width.inches:.2f}x{section.page_height.inches:.2f}; "
        f"margins={section.left_margin.inches:.2f},{section.right_margin.inches:.2f},"
        f"{section.top_margin.inches:.2f},{section.bottom_margin.inches:.2f}"
    )
for index, paragraph in enumerate(doc.paragraphs):
    text = paragraph.text.replace("\t", "[TAB]").strip()
    if text:
        style = paragraph.style.name
        runs = "; ".join(
            f"{run.text[:40]!r} font={run.font.name or '-'} size={run.font.size.pt if run.font.size else '-'} "
            f"bold={run.bold} italic={run.italic}" for run in paragraph.runs if run.text
        )
        lines.append(f"P{index} [{style}] {text}\n  {runs}")
for table_index, table in enumerate(doc.tables):
    lines.append(f"TABLE {table_index} rows={len(table.rows)} cols={len(table.columns)}")
    for row in table.rows:
        lines.append("  | ".join(cell.text.replace("\n", " / ") for cell in row.cells))
for section_index, section in enumerate(doc.sections, 1):
    for part_name, part in (("header", section.header), ("footer", section.footer)):
        for pindex, paragraph in enumerate(part.paragraphs):
            if paragraph.text.strip():
                lines.append(f"SECTION {section_index} {part_name} P{pindex}: {paragraph.text!r}")

lines.append("\nFRIEND PDF CONTENT")
reader = PdfReader(str(friend_pdf))
lines.append(f"Pages: {len(reader.pages)}")
for index, page in enumerate(reader.pages, 1):
    content = (page.extract_text() or "").strip()
    lines.append(f"\n--- PAGE {index} ---\n{content}")

output.write_text("\n".join(lines), encoding="utf-8")
print(output)
