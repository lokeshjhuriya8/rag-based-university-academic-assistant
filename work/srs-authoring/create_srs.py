from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(r"C:\Users\91966\Documents\Codex\2026-09-16\rag-based-university-academic-assistant-using-2")
TEMPLATE = Path(r"C:\Users\91966\Downloads\SRS Document.docx")
OUTPUT = ROOT / "outputs" / "RAG_Based_University_Academic_Assistant_SRS.docx"


def set_run_font(run, size: float = 10, bold: bool | None = None, italic: bool | None = None) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    run = paragraph.add_run(text)
    set_run_font(run, 9, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    tc_pr.append(shade)


def add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def style_sections(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(10)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)
    for name, size in (("Title", 18), ("Heading 1", 14), ("Heading 2", 12)):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)

    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def clear_document_body(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def add_body(doc: Document, text: str, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    p = doc.add_paragraph(style="Normal")
    p.alignment = align
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    set_run_font(run, 10)


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, 14 if level == 1 else 12, bold=True)


def add_table(doc: Document, headings: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
    table = doc.add_table(rows=1, cols=len(headings))
    # The supplied template has no built-in Table Grid style. Its native
    # default table style is retained and borders are added below if needed.
    table.autofit = False
    for index, heading in enumerate(headings):
        cell = table.rows[0].cells[index]
        set_cell_text(cell, heading, bold=True)
        shade_cell(cell, "D9E2F3")
        if widths:
            cell.width = Inches(widths[index])
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            set_cell_text(cells[index], value)
            if widths:
                cells[index].width = Inches(widths[index])
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph()


def configure_main_header_footer(section) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    header = section.header
    clear_story(header)
    header_p = header.add_paragraph()
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = header_p.add_run("RAG-Based University Academic Assistant Using LLM")
    set_run_font(run, 9, bold=True)
    footer = section.footer
    clear_story(footer)
    footer_p = footer.add_paragraph()
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer_p.add_run("Software Requirements Specification  |  Page ")
    set_run_font(run, 9)
    add_page_field(footer_p)


def configure_cover_header_footer(section) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    clear_story(section.header)
    clear_story(section.footer)


def clear_story(story) -> None:
    """Remove inherited template paragraphs and tables from a header/footer."""
    element = story._element
    for child in list(element):
        element.remove(child)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TEMPLATE, OUTPUT)
    doc = Document(OUTPUT)
    style_sections(doc)
    clear_document_body(doc)
    configure_cover_header_footer(doc.sections[0])

    for _ in range(6):
        doc.add_paragraph()
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("RAG-Based University\nAcademic Assistant Using LLM")
    set_run_font(run, 20, bold=True)
    subtitle = doc.add_paragraph(style="Title")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Software Requirements Specification")
    set_run_font(run, 16, bold=True)
    doc.add_paragraph()
    version = doc.add_paragraph(style="Title")
    version.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = version.add_run("Version 1.0")
    set_run_font(run, 14, bold=True)
    for _ in range(8):
        doc.add_paragraph()
    details = [
        "Academic Project Documentation",
        "Prepared for Project Review and Evaluation",
        f"Date: {date.today().strftime('%d %B %Y')}",
    ]
    for line in details:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(line), 11, bold=(line == details[0]))

    main_section = doc.add_section(WD_SECTION.NEW_PAGE)
    main_section.top_margin = Inches(1)
    main_section.bottom_margin = Inches(1)
    main_section.left_margin = Inches(1)
    main_section.right_margin = Inches(1)
    configure_main_header_footer(main_section)

    add_heading(doc, "Revision History", 1)
    add_table(doc, ["Date", "Version", "Description", "Author"], [[date.today().strftime("%d %b %Y"), "1.0", "Initial SRS for the RAG-Based University Academic Assistant.", "Project Team"]], [1.05, 0.85, 3.35, 1.25])

    doc.add_page_break()
    add_heading(doc, "Table of Contents", 1)
    toc = [
        "1. Introduction", "    1.1 Purpose", "    1.2 Scope", "    1.3 Definitions, Acronyms and Abbreviations",
        "    1.4 References", "    1.5 Technologies to be Used", "    1.6 Overview", "2. Overall Description",
        "    2.1 Product Perspective and Users", "    2.2 Architecture and Data Design", "    2.3 Assumptions and Dependencies",
        "3. Specific Requirements", "    3.1 Use-Case Reports", "    3.2 Functional Requirements", "    3.3 Supplementary Requirements",
        "4. Supporting Information", "5. Concerns / Queries / Doubts",
    ]
    for entry in toc:
        p = doc.add_paragraph(style="Normal")
        p.paragraph_format.space_after = Pt(2)
        set_run_font(p.add_run(entry), 10, bold=not entry.startswith("    "))

    doc.add_page_break()
    add_heading(doc, "1. Introduction", 1)
    add_heading(doc, "1.1 Purpose", 2)
    add_body(doc, "This Software Requirements Specification (SRS) defines the requirements for the RAG-Based University Academic Assistant Using LLM. The system is intended to help students, faculty members and evaluators obtain clear answers from approved university documents. It specifies the externally visible behavior, functional requirements, quality requirements, technical constraints and acceptance criteria of the project.")
    add_heading(doc, "1.2 Scope", 2)
    add_body(doc, "The application accepts university PDF documents such as attendance policies, timetables, examination notices, regulations and syllabi. It extracts text, divides it into overlapping passages, creates vector embeddings, stores them in ChromaDB and retrieves relevant passages when a user asks a question. The selected language model then produces a concise answer that is limited to the retrieved document context and displays the originating document and page as sources.")
    add_body(doc, "The project supports local development with Ollama and cloud deployment with Google Gemini. It does not replace university offices, authenticate official policies, perform OCR on image-only PDFs, or guarantee answers where the supplied documents contain no relevant information.")
    add_heading(doc, "1.3 Definitions, Acronyms and Abbreviations", 2)
    add_table(doc, ["Term", "Meaning"], [
        ["RAG", "Retrieval-Augmented Generation: retrieval of relevant passages before answer generation."],
        ["LLM", "Large Language Model used to generate a grounded natural-language response."],
        ["Embedding", "Numeric vector representation of text used for semantic similarity search."],
        ["ChromaDB", "Persistent vector database used to store passage embeddings and metadata."],
        ["Ollama", "Local model runtime used for development with llama3.2 and nomic-embed-text."],
        ["Gemini", "Google model provider used by the cloud deployment for chat and embeddings."],
        ["Manifest", "SHA-256 hash record used to identify unchanged, new and modified PDF files."],
    ], [1.35, 5.15])
    add_heading(doc, "1.4 References", 2)
    add_body(doc, "[1] RAG-Based University Academic Assistant project source code: app.py, rag.py, README.md and requirements.txt. [2] SRS Document.docx, supplied formatting template. [3] Software Requirements Specification Final.pdf, supplied content-organization reference. [4] Project configuration in .env.example.")
    add_heading(doc, "1.5 Technologies to be Used", 2)
    add_table(doc, ["Layer", "Technology", "Purpose"], [
        ["User interface", "Streamlit", "Web dashboard for PDF upload, indexing status and question answering."],
        ["Application", "Python", "Coordinates UI actions, configuration, indexing and retrieval."],
        ["PDF processing", "PyPDF", "Extracts selectable text from PDF pages."],
        ["Vector store", "ChromaDB", "Persists embeddings, passage text and source/page metadata."],
        ["Local AI", "Ollama: llama3.2 and nomic-embed-text", "Local chat generation and embedding during development."],
        ["Cloud AI", "Google GenAI SDK: Gemini", "Cloud chat generation and gemini-embedding-001 embeddings."],
        ["Configuration", ".env and Streamlit Secrets", "Stores provider configuration without placing keys in source code."],
    ], [1.1, 2.1, 3.3])
    add_heading(doc, "1.6 Overview", 2)
    add_body(doc, "Section 2 describes the product context, users, architecture, data and operational assumptions. Section 3 defines use cases and testable functional and non-functional requirements. Section 4 records supporting information, acceptance checks and known limitations. Section 5 records matters requiring project-review confirmation.")

    doc.add_page_break()
    add_heading(doc, "2. Overall Description", 1)
    add_heading(doc, "2.1 Product Perspective and Users", 2)
    add_body(doc, "The assistant is a document-grounded academic information system. It is not a general-purpose university chatbot: each response is generated only after retrieving passages from the uploaded knowledge base. The main user is a student looking for information from university notices or rules. Faculty, guides and evaluators can upload approved PDFs, observe indexing progress and verify cited sources.")
    add_table(doc, ["Actor", "Primary Interaction", "System Responsibility"], [
        ["Student / user", "Submits an academic question.", "Retrieve relevant indexed passages, generate a grounded response and show sources."],
        ["Document manager", "Uploads or replaces a PDF.", "Save the file locally and queue only the new or modified document for indexing."],
        ["Project evaluator", "Reviews the dashboard, answers and sources.", "Present current knowledge-base counts, indexing state and verifiable source/page references."],
        ["AI provider", "Receives embedding or generation request.", "Return vectors or response text; provider errors are reported without exposing credentials."],
    ], [1.25, 2.2, 3.05])
    add_heading(doc, "2.2 Architecture Diagram and Data Design", 2)
    add_body(doc, "The system follows the pipeline: PDF document → text extraction by page → overlapping text chunks → provider-specific embeddings → ChromaDB collection → similarity retrieval → selected LLM → answer with document/page sources. The Streamlit dashboard is the interaction layer. rag.py contains the provider abstraction, extraction, chunking, indexing, manifest handling, retrieval and answer-generation services.")
    add_body(doc, "A single background worker performs incremental indexing. ChromaDB writes are protected by a write lock, while retrieval reads remain available. Therefore, a user can ask about already indexed attendance or timetable documents while a newly uploaded syllabus is being embedded. After the worker completes successfully, the new document becomes searchable without a full rebuild.")
    add_table(doc, ["Stored Item", "Location", "Key Data"], [
        ["Uploaded PDF", "data/documents/", "Original file retained locally for later indexing."],
        ["Vector collection", "storage/chroma/", "Chunk text, embedding, source filename, page, chunk number, file hash and embedding model."],
        ["Index manifest", "storage/index_manifest*.json", "Filename-to-SHA-256 relationship used to avoid duplicate work."],
        ["Configuration", ".env or Streamlit Secrets", "Selected provider, model names and retrieval/chunk settings; no secret is displayed in the UI."],
    ], [1.35, 1.85, 3.3])
    add_heading(doc, "2.3 Assumptions and Dependencies", 2)
    add_body(doc, "The project assumes that PDFs contain extractable text and that uploaded documents are accurate, current and authorised for use. Local mode depends on a running Ollama service and downloaded models. Cloud mode depends on valid Streamlit Secrets, the Google Gemini service and available quota. A change of embedding provider or embedding model requires a separate compatible vector collection; incompatible vectors must not be mixed.")

    # Continue after the assumptions section to avoid an isolated final line
    # on a nearly empty page before the requirements begin.
    add_heading(doc, "3. Specific Requirements", 1)
    add_heading(doc, "3.1 Use-Case Reports", 2)
    add_table(doc, ["Use Case", "Actor", "Main Flow", "Postcondition"], [
        ["UC-01 Upload and index PDF", "Document manager", "Upload PDF → save locally → calculate SHA-256 → queue background task → extract, chunk, embed and store passages.", "New or modified document is available after successful indexing; unchanged file is skipped."],
        ["UC-02 Ask an academic question", "Student / user", "Enter question → embed query → retrieve top relevant chunks → send context to LLM → display answer and sources.", "User sees grounded answer or an explicit statement that the answer was not found."],
        ["UC-03 Continue chat during indexing", "Student / user", "Ask question while a PDF job is queued or embedding → search existing collection → generate answer.", "Chat remains usable; response is based on currently indexed documents."],
        ["UC-04 Review indexing status", "Document manager / evaluator", "Open knowledge-base panel → inspect document count, chunk count and job message.", "User can identify queued, indexing, complete or failed work."],
        ["UC-05 Replace a PDF", "Document manager", "Add updated file with same name → compare hash → embed replacement → update stored chunks and manifest.", "Old chunks for that source are replaced only after new embeddings are prepared."],
    ], [1.3, 1.1, 2.8, 1.3])
    add_heading(doc, "3.2 Functional Requirements", 2)
    add_table(doc, ["ID", "Requirement", "Acceptance Criterion"], [
        ["FR-001", "The system shall accept one or more PDF uploads from the dashboard.", "A selected PDF is stored in data/documents/ and is considered for indexing."],
        ["FR-002", "The system shall extract text page by page and split it into overlapping chunks.", "Each stored chunk retains its source filename, page number and chunk number."],
        ["FR-003", "The system shall calculate a SHA-256 file hash before indexing.", "An unchanged PDF is skipped and is not re-embedded."],
        ["FR-004", "The system shall index new or changed PDFs through one background worker.", "The upload action returns without waiting for all embedding work to finish."],
        ["FR-005", "The system shall protect ChromaDB writes from simultaneous unsafe writes.", "Indexing operations use the write lock; the collection is not cleared during normal incremental indexing."],
        ["FR-006", "The system shall allow retrieval while another document is indexing.", "A question about an old document is answered without waiting for an unrelated indexing job."],
        ["FR-007", "The system shall retrieve the configured number of relevant chunks for a question.", "The query embedding is searched against the active provider-compatible collection."],
        ["FR-008", "The system shall generate answers only from supplied retrieved context.", "When context lacks the answer, the response explicitly states that it was not found in indexed university documents."],
        ["FR-009", "The system shall show retrieved document and page sources.", "Displayed sources come only from returned chunk metadata; no source is invented."],
        ["FR-010", "The system shall support local Ollama mode.", "LLM_PROVIDER=ollama uses llama3.2 for chat and nomic-embed-text for embeddings."],
        ["FR-011", "The system shall support Gemini cloud mode.", "LLM_PROVIDER=gemini uses Streamlit Secrets for the key, Gemini chat model and gemini-embedding-001."],
        ["FR-012", "The system shall report useful operational errors.", "Missing provider access, empty knowledge base, non-text PDFs and failed jobs produce concise messages without exposing secrets."],
    ], [0.7, 3.55, 2.25])

    doc.add_page_break()
    add_heading(doc, "3.3 Supplementary Requirements", 2)
    add_table(doc, ["ID", "Quality Requirement", "Verification / Constraint"], [
        ["NFR-001", "Usability", "Dashboard shall keep chat input visible and readable, show upload/index controls and present sources clearly."],
        ["NFR-002", "Performance", "Existing-document questions shall not be deliberately blocked by an unrelated background indexing job."],
        ["NFR-003", "Reliability", "A failed new-document index shall not delete or make existing indexed documents unavailable."],
        ["NFR-004", "Maintainability", "Provider selection, configuration and embedding/chat behavior shall be isolated in reusable RAG functions."],
        ["NFR-005", "Security", "API keys shall be read from environment variables or Streamlit Secrets and shall not be hard-coded, committed or displayed."],
        ["NFR-006", "Traceability", "Every indexed passage shall retain source, page, chunk, file hash and embedding model metadata."],
        ["NFR-007", "Compatibility", "Ollama and Gemini embeddings shall be kept in compatible provider/model-specific collections to avoid dimension mixing."],
        ["NFR-008", "Portability", "Local mode shall work with the project virtual environment; cloud mode shall not attempt to access localhost Ollama."],
    ], [0.7, 1.55, 4.25])
    add_heading(doc, "3.4 External Interface Requirements", 2)
    add_body(doc, "The Streamlit interface shall provide a sidebar for PDF upload and indexing controls, a knowledge-base status view, a central chat conversation area, a question input and a source display. The application exposes no public REST API as part of the current project scope. Its external runtime interfaces are the local Ollama OpenAI-compatible endpoint in local mode and the official Google GenAI SDK in Gemini mode.")
    add_heading(doc, "3.5 Data and Security Requirements", 2)
    add_body(doc, "PDFs and persistent ChromaDB data are stored locally in the project deployment environment. Each chunk includes source and page metadata solely for traceability. The project should contain only approved university documents. Users must not upload confidential records unless storage, access and retention rules have been approved. Streamlit Cloud Secrets or local environment variables hold provider keys; error messages are sanitised so that a key is not echoed back to the user.")

    doc.add_page_break()
    add_heading(doc, "4. Supporting Information", 1)
    add_heading(doc, "4.1 Acceptance and Test Scenarios", 2)
    add_table(doc, ["Scenario", "Expected Result"], [
        ["Start with previously indexed PDFs.", "The application opens, the persistent collection remains available and prior documents can be searched."],
        ["Upload an unchanged PDF.", "The SHA-256 hash is recognised and the file is skipped without new embedding requests."],
        ["Upload a new syllabus PDF.", "A background job reports extraction, embedding and save progress while the dashboard remains interactive."],
        ["Ask about attendance while a new PDF is indexing.", "Retrieval uses existing chunks and the answer returns without waiting for the new PDF."],
        ["Ask about information present only in the completed new PDF.", "The new document is retrieved and its filename/page appears in the source list."],
        ["Run with unavailable provider or missing Gemini key.", "The interface shows a concise provider-specific error and does not require an OpenAI key."],
        ["Restart the application.", "Unchanged PDFs are not automatically re-embedded; the stored index and manifest are reused."],
    ], [2.45, 4.05])
    add_heading(doc, "4.2 Limitations and Future Enhancements", 2)
    add_body(doc, "The current system is limited by the quality and currency of the uploaded PDFs, text-extraction capability and model-provider availability. Image-only scanned PDFs require OCR before they can be indexed. Answers are informational and must be checked against official university communications. Gemini free-tier quotas may limit large indexing workloads, and model availability can change. Possible future work includes OCR integration, administrator access control, document version dashboard, multilingual support, feedback collection, evaluation datasets and accessibility testing.")
    add_heading(doc, "4.3 Source and Citation Policy", 2)
    add_body(doc, "The assistant must not invent citations. The source list is built only from metadata returned by similarity retrieval. Responses are instructed to cite factual claims using markers such as [Source 1], with the dashboard identifying the associated filename and page number.")
    add_heading(doc, "4.4 Deployment Notes", 2)
    add_body(doc, "For local development, the project uses LLM_PROVIDER=ollama with a running local Ollama instance. For Streamlit Cloud, it uses LLM_PROVIDER=gemini and a GEMINI_API_KEY stored only in Streamlit Secrets. The cloud deployment cannot use a laptop's localhost Ollama service.")

    doc.add_page_break()
    add_heading(doc, "5. Concerns / Queries / Doubts", 1)
    add_body(doc, "The following matters should be confirmed during project review: the approved set of university documents, the intended deployment environment, whether an OCR workflow is required for scanned notices, the expected volume of PDFs, and the acceptable Gemini quota/billing arrangement for demonstration use. These confirmations affect operational use but do not change the core RAG architecture described in this SRS.")
    add_body(doc, "No claim is made that answers replace official university decisions, that every document has been OCR processed, or that a cloud provider will always be available. Source citations are provided to help the user verify answers against the underlying documents.")

    settings = doc.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
