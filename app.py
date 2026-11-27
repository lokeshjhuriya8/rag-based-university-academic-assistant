"""Streamlit interface for the incremental University Academic AI Assistant."""
from __future__ import annotations

import hashlib
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from chat_history import (ChatHistoryError, clear_conversations, conversation_pdf,
                          delete_conversation, get_messages, initialize_database,
                          list_conversations, new_conversation_id,
                          rename_conversation, save_exchange)
from rag import (DOCUMENTS_DIR, answer, delete_document, document_inventory,
                 document_metrics, enqueue_unindexed_documents, evaluate_quiz,
                 generate_quiz, grade_short_answers, indexing_in_progress,
                 indexing_snapshot, quiz_remaining_seconds, QUIZ_TYPE_LABELS,
                 QUIZ_TYPES)

st.set_page_config(page_title="University Academic AI Assistant", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")


def add_styles() -> None:
    st.markdown("""<style>
    :root { --ink:#142b3d; --muted:#3f5b6d; --panel:#ffffff; --border:#b9c9d3; }
    .stApp { background:#f7f9fc; color:var(--ink); } .block-container { max-width:1120px; padding-top:1.8rem; }
    /* Leave ordinary Streamlit text to inherit its component-specific colours. */
    h1,h2,h3 { color:#0b2d4d !important; }
    [data-testid="stSidebar"] { background:var(--panel); border-right:1px solid #a9bac7; }
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label, [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:var(--ink) !important; opacity:1 !important; }
    .stButton > button,.stFormSubmitButton > button,[data-testid="stDownloadButton"] button,[data-testid="stFileUploaderDropzone"] button { background:#075b70 !important; color:#fff !important; border:1px solid #075b70 !important; border-radius:5px !important; font-weight:700 !important; opacity:1 !important; }
    .stButton > button *, .stFormSubmitButton > button *, [data-testid="stDownloadButton"] button *, [data-testid="stFileUploaderDropzone"] button *, [data-testid="stFileUploaderDropzone"] button svg { color:#fff !important; fill:currentColor !important; opacity:1 !important; }
    .stButton > button:hover,.stFormSubmitButton > button:hover,[data-testid="stDownloadButton"] button:hover,[data-testid="stFileUploaderDropzone"] button:hover { background:#063f4e !important; border-color:#063f4e !important; }
    button[kind="header"],button[data-testid="stSidebarCollapseButton"],[data-testid="stSidebarCollapsedControl"] button { background:#0b2d4d !important; color:#fff !important; border:2px solid #075b70 !important; border-radius:5px !important; opacity:1 !important; }
    button[kind="header"] svg,button[data-testid="stSidebarCollapseButton"] svg,[data-testid="stSidebarCollapsedControl"] button svg { color:#fff !important; fill:currentColor !important; opacity:1 !important; }
    .stTextInput input { color:var(--ink) !important; background:var(--panel) !important; border:1px solid #56758a !important; border-radius:5px !important; }
    [data-testid="stTextArea"] textarea { color:var(--ink) !important; background:var(--panel) !important; border:1px solid #56758a !important; opacity:1 !important; }
    [data-testid="stExpander"] { background:var(--panel); border:1px solid #c4d1da; }
    [data-testid="stMetric"] { background:var(--panel); border:1px solid #c4d1da; border-radius:8px; padding:.7rem; }
    /* These widgets have their own theme tokens, so set foregrounds on the light cards explicitly. */
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color:var(--ink) !important; opacity:1 !important; }
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color:var(--muted) !important; opacity:1 !important; }
    [data-testid="stTextInput"] [data-testid="stWidgetLabel"], [data-testid="stTextInput"] [data-testid="stWidgetLabel"] *,
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"], [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] *,
    [data-testid="stRadio"] [data-testid="stWidgetLabel"], [data-testid="stRadio"] [data-testid="stWidgetLabel"] * { color:var(--ink) !important; }
    [data-testid="stRadio"] [data-testid="stRadioOption"],
    [data-testid="stRadio"] [data-testid="stRadioOption"] *,
    [data-testid="stRadio"] label { color:var(--ink) !important; opacity:1 !important; }
    /* Selectbox values are rendered in an internal input by current Streamlit versions. */
    [data-testid="stSelectbox"] input, [data-testid="stSelectbox"] [role="combobox"] {
        color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important;
        background-color:var(--panel) !important; caret-color:var(--ink) !important; opacity:1 !important;
    }
    [data-testid="stSelectbox"] button { color:var(--ink) !important; }
    [data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg { color:var(--ink) !important; fill:currentColor !important; opacity:1 !important; }
    [data-testid="stMultiSelect"] input, [data-testid="stMultiSelect"] [role="combobox"],
    [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"], [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] * { color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; opacity:1 !important; }
    [data-testid="stMultiSelect"] [role="combobox"], [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] { background:var(--panel) !important; }
    /* Dropdowns are portal-mounted, so they need an explicit surface and option states. */
    [data-testid="stSelectboxVirtualDropdown"], [data-testid="stMultiSelectDropdown"],
    [data-baseweb="popover"]:has([role="listbox"]), [data-baseweb="popover"]:has([role="menu"]) {
        background:var(--panel) !important; color:var(--ink) !important;
        border:1px solid #8da5b5 !important; border-radius:6px !important;
        box-shadow:0 6px 18px rgba(20,43,61,.18) !important; opacity:1 !important;
    }
    [data-testid="stSelectboxVirtualDropdown"] [role="listbox"], [data-testid="stMultiSelectDropdown"] [role="listbox"],
    [data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] [role="menu"] { background:var(--panel) !important; color:var(--ink) !important; }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"], [data-testid="stSelectboxVirtualDropdown"] [role="option"] *,
    [data-testid="stMultiSelectDropdown"] [role="option"], [data-testid="stMultiSelectDropdown"] [role="option"] *,
    [data-baseweb="popover"] [role="option"], [data-baseweb="popover"] [role="menuitem"] { color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; opacity:1 !important; }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered], [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused], [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
    [data-testid="stMultiSelectDropdown"] [role="option"][data-hovered], [data-testid="stMultiSelectDropdown"] [role="option"][data-focused], [data-testid="stMultiSelectDropdown"] [role="option"][aria-selected="true"],
    [data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [role="menuitem"]:hover { background:#dcecf4 !important; color:#0b2d4d !important; }
    [data-testid="stSelectboxVirtualDropdown"] [data-item-hl], [data-testid="stMultiSelectDropdown"] [data-item-hl] { background:transparent !important; }
    [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered] [data-item-hl], [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused] [data-item-hl],
    [data-testid="stMultiSelectDropdown"] [role="option"][data-hovered] [data-item-hl], [data-testid="stMultiSelectDropdown"] [role="option"][data-focused] [data-item-hl] { background:#dcecf4 !important; }
    [data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label * { color:var(--ink) !important; opacity:1 !important; }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color:var(--ink) !important; opacity:1 !important; }
    /* Uploaded-file rows are separate Streamlit components, not ordinary sidebar text. */
    [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploaderFileName"], [data-testid="stFileUploaderFileName"] *,
    [data-testid="stFileUploaderFileData"], [data-testid="stFileUploaderFileData"] *,
    [data-testid="stFileUploaderFile"] svg { color:var(--ink) !important; fill:var(--ink) !important; opacity:1 !important; }
    /* Current and legacy Streamlit alerts need their own foregrounds. */
    [data-testid="stAlert"], .stAlertContainer { border-radius:6px; }
    [data-testid="stAlert"] *, .stAlertContainer * { opacity:1 !important; }
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    .stAlertContainer [data-testid="stMarkdownContainer"], .stAlertContainer p { color:inherit !important; }
    [data-testid="stAlert"] svg, .stAlertContainer svg { fill:currentColor !important; }
    .stAlertContainer:has([data-testid="stAlertContentSuccess"]) { background:#eaf7ef !important; border:1px solid #74b98b !important; color:#135c32 !important; }
    .stAlertContainer:has([data-testid="stAlertContentWarning"]) { background:#fff7df !important; border:1px solid #d7a72c !important; color:#694d00 !important; }
    .stAlertContainer:has([data-testid="stAlertContentError"]) { background:#fdecec !important; border:1px solid #d58989 !important; color:#8a1f1f !important; }
    .stAlertContainer:has([data-testid="stAlertContentInfo"]) { background:#eef5fb !important; border:1px solid #8db5d3 !important; color:#164d72 !important; }
    </style>""", unsafe_allow_html=True)


def documents() -> list[Path]:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(DOCUMENTS_DIR.glob("*.pdf"), key=lambda item: item.name.lower())


def file_size(size_bytes: int) -> str:
    return f"{size_bytes / 1024:.1f} KB" if size_bytes < 1024 * 1024 else f"{size_bytes / (1024 * 1024):.2f} MB"


def show_sources(sources: list[dict[str, object]]) -> None:
    with st.expander("Sources used for this answer"):
        for source in sources:
            st.markdown(f"**{source.get('source', 'Unknown source')} — page {source.get('page', '?')}**")
            if source.get("text"):
                st.write(source["text"])


def show_job_notice() -> None:
    active = [job for job in indexing_snapshot() if job.get("state") in {"queued", "indexing"}]
    if active:
        st.info("New PDFs are indexing in the background. Existing indexed documents remain searchable.")
        for job in active:
            st.caption(f"{job['filename']}: {job.get('message', 'Indexing…')}")


def _display_time(timestamp: str) -> str:
    """Render the database's UTC timestamp in a compact sidebar-friendly form."""
    try:
        return datetime.fromisoformat(timestamp).astimezone().strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return timestamp


def _conversation_items(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Convert stored user/assistant messages back to the existing UI shape."""
    items: list[dict[str, object]] = []
    pending_question: str | None = None
    for message in messages:
        if message.get("role") == "user":
            pending_question = str(message.get("content", ""))
        elif message.get("role") == "assistant" and pending_question is not None:
            items.append(
                {
                    "question": pending_question,
                    "answer": str(message.get("content", "")),
                    "sources": list(message.get("sources", [])),
                }
            )
            pending_question = None
    return items


def _start_new_chat() -> None:
    """Create an in-memory chat ID; the database row is created after its first answer."""
    st.session_state.active_conversation_id = new_conversation_id()
    st.session_state.conversation = []
    st.session_state.history_rename_id = None
    st.session_state.history_delete_id = None


def _open_conversation(conversation_id: str) -> None:
    messages = get_messages(conversation_id)
    st.session_state.active_conversation_id = conversation_id
    st.session_state.conversation = _conversation_items(messages)
    st.session_state.history_rename_id = None
    st.session_state.history_delete_id = None


def chat_history_sidebar() -> None:
    """Render persistent conversation controls without touching RAG documents."""
    with st.sidebar:
        st.divider()
        st.subheader("Chat History")
        if st.button("＋ New chat", key="new_chat", use_container_width=True):
            _start_new_chat()
            st.rerun()
        search = st.text_input("Search chat history", key="history_search", placeholder="Search questions or answers")
        try:
            conversations = list_conversations(search)
        except ChatHistoryError as error:
            st.error(str(error))
            return

        if not conversations:
            st.caption("No saved conversations yet.")
            return

        if st.button("🗑 Clear all history", key="clear_chat_history", use_container_width=True):
            st.session_state.confirm_clear_history = True
        if st.session_state.get("confirm_clear_history"):
            st.warning("Clear all saved conversations? Uploaded PDFs and the knowledge base will not be affected.")
            confirm, cancel = st.columns(2)
            if confirm.button("Confirm clear", key="confirm_clear_history", use_container_width=True):
                try:
                    clear_conversations()
                    _start_new_chat()
                    st.session_state.confirm_clear_history = False
                    st.rerun()
                except ChatHistoryError as error:
                    st.error(str(error))
            if cancel.button("Cancel", key="cancel_clear_history", use_container_width=True):
                st.session_state.confirm_clear_history = False
                st.rerun()

        for conversation in conversations:
            conversation_id = str(conversation["conversation_id"])
            title = str(conversation["title"])
            with st.expander(title, expanded=conversation_id == st.session_state.get("active_conversation_id")):
                st.caption(f"{_display_time(str(conversation['updated_at']))} · {conversation['message_count']} messages")
                open_column, rename_column, delete_column = st.columns(3)
                if open_column.button("Open", key=f"open_chat_{conversation_id}", use_container_width=True):
                    try:
                        _open_conversation(conversation_id)
                        st.rerun()
                    except ChatHistoryError as error:
                        st.error(str(error))
                if rename_column.button("✎ Rename", key=f"rename_chat_{conversation_id}", use_container_width=True):
                    st.session_state.history_rename_id = conversation_id
                    st.session_state.history_delete_id = None
                if delete_column.button("🗑 Delete", key=f"delete_chat_{conversation_id}", use_container_width=True):
                    st.session_state.history_delete_id = conversation_id
                    st.session_state.history_rename_id = None

                if st.session_state.get("history_rename_id") == conversation_id:
                    updated_title = st.text_input("Conversation title", value=title, key=f"title_{conversation_id}")
                    save, cancel = st.columns(2)
                    if save.button("Save name", key=f"save_title_{conversation_id}", use_container_width=True):
                        try:
                            rename_conversation(conversation_id, updated_title)
                            st.session_state.history_rename_id = None
                            st.rerun()
                        except ChatHistoryError as error:
                            st.error(str(error))
                    if cancel.button("Cancel", key=f"cancel_title_{conversation_id}", use_container_width=True):
                        st.session_state.history_rename_id = None
                        st.rerun()

                if st.session_state.get("history_delete_id") == conversation_id:
                    st.warning(f"Delete **{title}**? This deletes only this saved chat, not any PDF or indexed document.")
                    confirm, cancel = st.columns(2)
                    if confirm.button("Confirm delete", key=f"confirm_delete_chat_{conversation_id}", use_container_width=True):
                        try:
                            delete_conversation(conversation_id)
                            if st.session_state.get("active_conversation_id") == conversation_id:
                                _start_new_chat()
                            st.rerun()
                        except ChatHistoryError as error:
                            st.error(str(error))
                    if cancel.button("Cancel", key=f"cancel_delete_chat_{conversation_id}", use_container_width=True):
                        st.session_state.history_delete_id = None
                        st.rerun()

                try:
                    transcript = get_messages(conversation_id)
                    pdf = conversation_pdf(title, str(conversation["created_at"]), transcript)
                    st.download_button(
                        "⇩ Export PDF",
                        data=pdf,
                        file_name=f"{title[:48].replace('/', '-') or 'conversation'}.pdf",
                        mime="application/pdf",
                        key=f"export_chat_{conversation_id}",
                        use_container_width=True,
                    )
                except ChatHistoryError as error:
                    st.caption(f"Export unavailable: {error}")


def upload_documents() -> None:
    with st.sidebar:
        st.title("Knowledge Base")
        st.write("Upload approved university PDF documents.")
        uploaded_files = st.file_uploader("Upload PDF documents", type="pdf", accept_multiple_files=True)
        if uploaded_files:
            added = 0
            for uploaded in uploaded_files:
                safe_name = Path(uploaded.name).name
                payload = uploaded.getvalue()
                destination = DOCUMENTS_DIR / safe_name
                if not destination.exists() or hashlib.sha256(destination.read_bytes()).digest() != hashlib.sha256(payload).digest():
                    destination.write_bytes(payload)
                    added += 1
            queued = enqueue_unindexed_documents(documents())
            if queued:
                st.success(f"{queued} PDF(s) added to the indexing queue.")
            elif added:
                st.info("The PDFs were saved; matching versions are already indexed or queued.")
        if st.button("Check and index new PDFs", use_container_width=True):
            queued = enqueue_unindexed_documents(documents())
            st.success(f"Started background indexing for {queued} PDF(s).") if queued else st.info("No new or changed PDFs need indexing.")
        if st.button("Refresh indexing status", use_container_width=True):
            st.rerun()
        st.divider()
        metrics = document_metrics()
        st.subheader("Status")
        st.write(f"Documents: **{metrics['total_documents']}**")
        st.write(f"Indexed chunks: **{metrics['total_chunks']}**")
        show_job_notice()


def home_page(metrics: dict[str, int]) -> None:
    st.title("University Academic AI Assistant")
    st.write("Ask about university policies, attendance, examinations, courses, or schedules. Every answer is based on retrieved PDF passages.")
    first, second, third = st.columns(3)
    first.metric("Documents", metrics["total_documents"])
    second.metric("Indexed chunks", metrics["total_chunks"])
    third.metric("Answer mode", "Retrieved sources only")
    st.divider()
    st.subheader("Ask a question")
    with st.form("question_form", clear_on_submit=True):
        question = st.text_input("Your question", placeholder="Example: What is the minimum attendance requirement?")
        submitted = st.form_submit_button("Search and answer")
    if submitted:
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            history: list[dict[str, str]] = []
            for previous in st.session_state.conversation:
                history.extend(({"role": "user", "content": previous["question"]}, {"role": "assistant", "content": previous["answer"]}))
            try:
                if indexing_in_progress():
                    st.info("A new document is currently being indexed. This answer uses documents already available in the knowledge base.")
                with st.spinner("Searching indexed university documents…"):
                    response, sources = answer(question.strip(), history)
                st.session_state.conversation.append({"question": question.strip(), "answer": response, "sources": sources})
                if not st.session_state.get("active_conversation_id"):
                    st.session_state.active_conversation_id = new_conversation_id()
                try:
                    save_exchange(st.session_state.active_conversation_id, question.strip(), response, sources)
                except ChatHistoryError as error:
                    st.warning(str(error))
            except Exception as error:
                st.error(str(error))
    if st.session_state.conversation:
        st.divider(); st.subheader("Answers")
        for item in st.session_state.conversation:
            st.markdown(f"**Question:** {item['question']}"); st.markdown("**Answer:**"); st.markdown(item["answer"]); show_sources(item["sources"]); st.divider()


def document_dashboard(metrics: dict[str, int]) -> None:
    st.title("Document Dashboard")
    st.write("Review uploaded PDFs, indexing results and document-level actions.")
    columns = st.columns(4)
    columns[0].metric("Total Documents", metrics["total_documents"]); columns[1].metric("Total Indexed Chunks", metrics["total_chunks"])
    columns[2].metric("Successfully Indexed", metrics["indexed_documents"]); columns[3].metric("Pending or Failed", metrics["pending_or_failed"])
    show_job_notice()
    inventory = document_inventory()
    if not inventory:
        st.info("No PDFs are stored yet. Upload one from the Knowledge Base sidebar.")
        return
    st.subheader("Document library")
    for item in inventory:
        left, center, action = st.columns([4, 3, 3])
        with left:
            st.markdown(f"**{item['name']}**"); st.caption(f"{file_size(int(item['size_bytes']))} · {item['chunks']} indexed chunks")
        with center:
            st.write(f"Status: **{item['status']}**")
            if item["message"]: st.caption(str(item["message"]))
        with action:
            if st.button("View information", key=f"info_{item['name']}", use_container_width=True): st.session_state.document_info = item["name"]
            if st.button("Delete document", key=f"delete_{item['name']}", use_container_width=True): st.session_state.pending_delete = item["name"]
        if st.session_state.get("document_info") == item["name"]:
            st.info(f"{item['name']} — {file_size(int(item['size_bytes']))}, {item['chunks']} chunks, status: {item['status']}.")
        if st.session_state.get("pending_delete") == item["name"]:
            st.warning(f"Delete **{item['name']}**? This removes its PDF and all matching ChromaDB chunks. Other PDFs are not affected.")
            confirm, cancel = st.columns(2)
            if confirm.button("Yes, delete permanently", key=f"confirm_{item['name']}"):
                try:
                    result = delete_document(item["name"]); st.session_state.pending_delete = None
                    st.success(f"Deleted {result['filename']} and {result['removed_chunks']} indexed chunk(s)."); st.rerun()
                except Exception as error: st.error(f"Could not delete {item['name']}: {error}")
            if cancel.button("Cancel", key=f"cancel_{item['name']}"):
                st.session_state.pending_delete = None; st.rerun()
        st.divider()
    if st.button("Refresh document dashboard"): st.rerun()


def _format_duration(seconds: int) -> str:
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _clear_quiz_widget_values() -> None:
    for key in list(st.session_state):
        if key.startswith(("quiz_choice_", "quiz_fill_", "quiz_short_")):
            del st.session_state[key]


def _reset_quiz() -> None:
    _clear_quiz_widget_values()
    for key in ("quiz", "quiz_answers", "quiz_index", "quiz_submitted", "confirm_submit", "quiz_results", "quiz_started_at", "quiz_deadline", "quiz_submission_time", "quiz_expired", "quiz_grading_warning", "quiz_config"):
        st.session_state.pop(key, None)


def _submit_quiz(expired: bool = False) -> None:
    """Grade once, preserving the result for every later Streamlit rerun."""
    if st.session_state.get("quiz_submitted"):
        return
    quiz = st.session_state.get("quiz") or []
    answers = st.session_state.get("quiz_answers", {})
    try:
        short_grades = grade_short_answers(quiz, answers)
        st.session_state.quiz_grading_warning = None
    except Exception as error:
        short_grades = {}
        st.session_state.quiz_grading_warning = f"AI short-answer grading could not complete: {error}. Those answers are marked for manual review."
    st.session_state.quiz_results = evaluate_quiz(quiz, answers, short_grades)
    st.session_state.quiz_submission_time = time.time()
    st.session_state.quiz_expired = expired
    st.session_state.quiz_submitted = True
    st.session_state.confirm_submit = False


@st.fragment(run_every=1.0)
def _quiz_countdown() -> None:
    """Refresh only the timer; the deadline itself remains fixed in session state."""
    deadline = st.session_state.get("quiz_deadline")
    if not deadline or st.session_state.get("quiz_submitted"):
        return
    remaining = quiz_remaining_seconds(float(deadline))
    st.metric("Time remaining", _format_duration(remaining))
    if remaining <= 0:
        _submit_quiz(expired=True)
        st.rerun(scope="app")


def _correct_answer_label(item: dict[str, object]) -> str:
    answer = str(item.get("correct_answer", ""))
    if item.get("question_type") == "multiple_choice":
        return f"{answer}. {item.get('options', {}).get(answer, '')}"
    return answer


def show_quiz_results() -> None:
    results = st.session_state.get("quiz_results") or {}
    questions = results.get("questions", [])
    if st.session_state.get("quiz_expired"):
        st.warning("Time expired. Your saved answers were submitted automatically and can no longer be changed.")
    if st.session_state.get("quiz_grading_warning"):
        st.warning(st.session_state.quiz_grading_warning)
    start = st.session_state.get("quiz_started_at")
    submitted = st.session_state.get("quiz_submission_time")
    time_taken = int(max(0, float(submitted or time.time()) - float(start or submitted or time.time())))
    first, second, third, fourth = st.columns(4)
    first.metric("Total questions", int(results.get("total_questions", 0)))
    second.metric("Correct", int(results.get("correct", 0)))
    third.metric("Incorrect", int(results.get("incorrect", 0)))
    fourth.metric("Unanswered", int(results.get("unanswered", 0)))
    first, second, third, fourth = st.columns(4)
    first.metric("Total marks", int(results.get("total_marks", 0)))
    second.metric("Marks obtained", int(results.get("marks_obtained", 0)))
    third.metric("Percentage", f"{float(results.get('percentage', 0)):.0f}%")
    fourth.metric("Time taken", _format_duration(time_taken))
    st.caption("Short-answer grades are AI estimates and may require manual review.")
    st.subheader("Review answers")
    for item in questions:
        number = int(item["index"]) + 1
        status = "Correct" if item.get("correct") else ("Unanswered" if item.get("answer") == "No answer" else "Review")
        with st.expander(f"Question {number}: {status}"):
            st.caption(QUIZ_TYPE_LABELS.get(str(item.get("question_type")), "Question"))
            st.write(item["question"])
            st.write(f"Your answer: **{item.get('answer', 'No answer')}**")
            st.write(f"Correct answer: **{_correct_answer_label(item)}**")
            st.write(f"Marks: **{item.get('marks', 0)} / {item.get('max_marks', 0)}**")
            st.write(f"Explanation: {item.get('explanation', '')}")
            if item.get("question_type") == "short_answer":
                st.info(f"AI grading feedback: {item.get('feedback', 'Manual review is required.')}")
            st.caption(f"Source: {item.get('source', 'Unknown')} — page {item.get('page', '?')}")


def _save_answer(index: int, answer_value: str) -> None:
    if answer_value.strip():
        st.session_state.quiz_answers[index] = answer_value.strip()
    else:
        st.session_state.quiz_answers.pop(index, None)


def _render_quiz_question(quiz: list[dict[str, object]], index: int) -> None:
    question = quiz[index]
    question_type = str(question.get("question_type", "multiple_choice"))
    previous = str(st.session_state.quiz_answers.get(index, ""))
    st.divider()
    st.subheader(f"Question {index + 1} of {len(quiz)}")
    st.caption(f"{QUIZ_TYPE_LABELS[question_type]} · {question.get('max_marks', 1)} mark(s)")
    st.write(question["question"])
    if question_type == "multiple_choice":
        labels = [f"{letter}. {question['options'][letter]}" for letter in ("A", "B", "C", "D")]
        selected = st.radio("Choose one answer", labels, index=("ABCD".index(previous) if previous in {"A", "B", "C", "D"} else None), key=f"quiz_choice_{index}")
        if selected:
            _save_answer(index, selected[0])
    elif question_type == "true_false":
        selected = st.radio("Choose True or False", ["True", "False"], index=(["True", "False"].index(previous) if previous in {"True", "False"} else None), key=f"quiz_choice_{index}")
        if selected:
            _save_answer(index, selected)
    elif question_type == "fill_blank":
        _save_answer(index, st.text_input("Your answer", value=previous, key=f"quiz_fill_{index}"))
    else:
        _save_answer(index, st.text_area("Your short answer", value=previous, key=f"quiz_short_{index}", height=130, placeholder="Answer using the indexed academic material."))


def quiz_page() -> None:
    st.title("AI Quiz Generator")
    st.write("Create timed, source-grounded quizzes from indexed academic documents. Answers remain hidden until submission.")
    items = [item for item in document_inventory() if item["status"] == "Indexed" and int(item["chunks"]) > 0]
    if not items:
        st.info("Upload and finish indexing at least one text-based PDF before generating a quiz.")
        return
    quiz = st.session_state.get("quiz")
    if not quiz:
        source_names = [str(item["name"]) for item in items]
        source_choice = st.selectbox("Documents for this quiz", ["All indexed documents", *source_names])
        question_count = st.selectbox("Number of questions", [5, 10, 15, 20])
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
        mixed = st.checkbox("Mixed Quiz (all four question types)", value=True)
        selected_types = list(QUIZ_TYPES) if mixed else st.multiselect("Question types", list(QUIZ_TYPES), format_func=lambda item: QUIZ_TYPE_LABELS[item], default=["multiple_choice"])
        timer_choice = st.selectbox("Timer duration", ["5 minutes", "10 minutes", "15 minutes", "30 minutes", "Custom"])
        custom_minutes = st.number_input("Custom timer (minutes)", min_value=1, max_value=180, value=20, step=1) if timer_choice == "Custom" else None
        short_marks = st.selectbox("Marks for each short answer", [2, 3, 5, 10], index=2)
        create_quiz = st.button("Generate quiz", key="generate_quiz", type="primary")
        if create_quiz:
            if not selected_types:
                st.warning("Choose at least one question type.")
                return
            minutes = int(custom_minutes) if custom_minutes is not None else int(timer_choice.split()[0])
            try:
                with st.spinner("Creating source-grounded questions…"):
                    questions = generate_quiz(None if source_choice == "All indexed documents" else [source_choice], question_count, difficulty, selected_types, short_marks)
                st.session_state.quiz = questions
                st.session_state.quiz_answers = {}
                st.session_state.quiz_index = 0
                st.session_state.quiz_submitted = False
                st.session_state.confirm_submit = False
                st.session_state.quiz_results = None
                st.session_state.quiz_started_at = None
                st.session_state.quiz_deadline = None
                st.session_state.quiz_expired = False
                st.session_state.quiz_config = {"minutes": minutes, "types": selected_types}
                _clear_quiz_widget_values()
                st.rerun()
            except Exception as error:
                st.error(str(error))
        return

    if st.session_state.get("quiz_submitted"):
        show_quiz_results()
        if st.button("Generate New Quiz"):
            _reset_quiz()
            st.rerun()
        return

    if not st.session_state.get("quiz_started_at"):
        config = st.session_state.get("quiz_config", {})
        st.info(f"Your quiz has {len(quiz)} questions. The {config.get('minutes', 10)}-minute timer starts only when you select Start Quiz.")
        if st.button("Start Quiz", type="primary"):
            started_at = time.time()
            st.session_state.quiz_started_at = started_at
            st.session_state.quiz_deadline = started_at + int(config.get("minutes", 10)) * 60
            st.rerun()
        if st.button("Discard generated quiz"):
            _reset_quiz()
            st.rerun()
        return

    deadline = float(st.session_state.quiz_deadline)
    if quiz_remaining_seconds(deadline) <= 0:
        _submit_quiz(expired=True)
        st.rerun()
    _quiz_countdown()
    index = int(st.session_state.get("quiz_index", 0))
    _render_quiz_question(quiz, index)
    back, forward, submit = st.columns(3)
    if back.button("Previous", disabled=index == 0):
        st.session_state.quiz_index = index - 1
        st.rerun()
    if forward.button("Next", disabled=index == len(quiz) - 1):
        st.session_state.quiz_index = index + 1
        st.rerun()
    if submit.button("Submit Quiz"):
        unanswered = len(quiz) - len(st.session_state.quiz_answers)
        if unanswered:
            st.session_state.confirm_submit = True
            st.warning(f"You have {unanswered} unanswered question(s). Confirm submission to score it anyway.")
        else:
            _submit_quiz()
            st.rerun()
    if st.session_state.get("confirm_submit") and st.button("Confirm submit with unanswered questions"):
        _submit_quiz()
        st.rerun()


add_styles(); DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
try:
    initialize_database()
except ChatHistoryError as error:
    st.error(str(error))
for key, value in (("conversation", []), ("active_conversation_id", None), ("history_rename_id", None), ("history_delete_id", None), ("confirm_clear_history", False), ("pending_delete", None), ("quiz", None), ("quiz_answers", {}), ("quiz_index", 0), ("quiz_submitted", False), ("confirm_submit", False), ("quiz_results", None), ("quiz_started_at", None), ("quiz_deadline", None), ("quiz_submission_time", None), ("quiz_expired", False), ("quiz_grading_warning", None), ("quiz_config", {})):
    if key not in st.session_state: st.session_state[key] = value
enqueue_unindexed_documents(documents()); upload_documents(); chat_history_sidebar(); metrics = document_metrics()
with st.sidebar:
    st.divider(); page = st.radio("Navigate", ["Home / Ask a Question", "Document Dashboard", "AI Quiz Generator"])
if page == "Home / Ask a Question": home_page(metrics)
elif page == "Document Dashboard": document_dashboard(metrics)
else: quiz_page()
