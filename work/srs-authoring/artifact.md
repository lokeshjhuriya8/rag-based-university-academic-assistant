# SRS document execution contract

- **Reference:** `C:\Users\91966\Downloads\SRS Document.docx`; SHA-256 `F4A8BAEF2D607273474D55514A88B92F35ECEDD254A816A6FFA98CEB417B7923`.
- **Evidence:** section audit and style evidence at `work/srs-authoring/template-style-evidence.json`; text and structural inventory at `work/srs-authoring/reference-inspection.txt`. The packaged renderer could not run because LibreOffice is not installed, so the reference page count is unresolved until Word-based PDF export is used during final QA.
- **Page system:** two letter portrait sections; 1-inch margins on every edge. The final follows this with a cover section and a main-content section.
- **Typography:** Template body guidance uses Times New Roman, 10 pt. Title and heading roles are the template's native `Title`, `Heading 1`, and `Heading 2` styles. Body content is normal/Body Text-like, left aligned, 10 pt Times New Roman. The final will retain that hierarchy and will not use a separate design system.
- **Components:** title-page project/SRS/version blocks; a four-column revision-history table; a contents page; section headings; requirement and glossary tables; headers/footers with page numbers. The template's instruction blocks and angle-bracket placeholders are remove-only.
- **Content flow:** Cover; revision history; contents; 1 Introduction; 2 Overall Description; 3 Specific Requirements; 4 Supporting Information; 5 Concerns / Queries / Doubts.
- **Slot map:** `<Project Name>` becomes the project title; `Version <1.0>` becomes version 1.0; the template revision table becomes one initial-release row; all bracketed guidance is removed; the later section slots are replaced with SRS content tailored to the RAG-Based University Academic Assistant project.
- **Package preservation:** `word/styles.xml`, `word/theme/theme1.xml`, `word/fontTable.xml`, `word/numbering.xml`, and `word/media/image1.jpg` are style/presentation source material. The new document is made from a copy of the template, and the original retained reference is never modified.
- **Fidelity gates:** retain letter portrait geometry, 1-inch margins, Times New Roman body typography, title/heading hierarchy, and conventional revision/contents/section flow. Verify the final document with a Word PDF export and inspect every rendered page.

## Verification record

- The final document was exported through Microsoft Word and rendered to eleven PNG pages under `work/srs-authoring/final-render`; every page was inspected.
- Final audit: two letter-portrait sections with 1-inch margins; 95 body paragraphs; 9 tables; 14,919 Times New Roman characters; no template placeholders found.
- The retained template SHA-256 was rechecked after authoring and remains `F4A8BAEF2D607273474D55514A88B92F35ECEDD254A816A6FFA98CEB417B7923`.
