"""Persistent SQLite storage and export helpers for academic-assistant chats."""
from __future__ import annotations

import json
import sqlite3
import textwrap
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator


ROOT = Path(__file__).parent
DATABASE_PATH = ROOT / "storage" / "chat_history.db"
MAX_TITLE_LENGTH = 72


class ChatHistoryError(RuntimeError):
    """Raised when persistent chat storage cannot complete an operation."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_conversation_id() -> str:
    """Return an ID before the conversation is persisted on its first answer."""
    return str(uuid.uuid4())


def title_from_question(question: str) -> str:
    cleaned = " ".join(question.split())
    if len(cleaned) <= MAX_TITLE_LENGTH:
        return cleaned or "New conversation"
    return f"{cleaned[: MAX_TITLE_LENGTH - 1].rstrip()}…"


def _connect(database_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


@contextmanager
def _database(database_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    """Commit or roll back an operation and always release Windows file handles."""
    connection = _connect(database_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    """Create the history schema if it does not already exist."""
    try:
        with _database(database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    source_references TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_timestamp
                    ON messages(conversation_id, timestamp, message_id);
                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                    ON conversations(updated_at DESC);
                """
            )
    except sqlite3.Error as error:
        raise ChatHistoryError("Chat history database could not be initialized.") from error


def _safe_sources(sources: Iterable[dict[str, object]] | None) -> str:
    references = []
    for source in sources or []:
        name = str(source.get("source", "")).strip()
        page = source.get("page")
        if name and isinstance(page, int):
            references.append({"source": name, "page": page})
    return json.dumps(references, ensure_ascii=False)


def _decode_sources(payload: str) -> list[dict[str, object]]:
    try:
        values = json.loads(payload)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, dict)]


def save_exchange(
    conversation_id: str,
    question: str,
    answer: str,
    sources: Iterable[dict[str, object]] | None,
    database_path: Path = DATABASE_PATH,
) -> None:
    """Persist one completed user/assistant exchange atomically."""
    now = _now()
    try:
        with _database(database_path) as connection:
            connection.execute(
                """
                INSERT INTO conversations (conversation_id, user_id, title, created_at, updated_at)
                VALUES (?, NULL, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (conversation_id, title_from_question(question), now, now),
            )
            connection.executemany(
                """
                INSERT INTO messages (conversation_id, role, content, timestamp, source_references)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    (conversation_id, "user", question, now, "[]"),
                    (conversation_id, "assistant", answer, now, _safe_sources(sources)),
                ),
            )
    except sqlite3.Error as error:
        raise ChatHistoryError("The answer was generated, but the chat could not be saved.") from error


def list_conversations(search: str = "", database_path: Path = DATABASE_PATH) -> list[dict[str, str | int]]:
    """List chats, optionally matching their title, questions, or answers."""
    query = """
        SELECT c.conversation_id, c.title, c.created_at, c.updated_at,
               (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.conversation_id) AS message_count
        FROM conversations c
        WHERE (
            ? = '' OR c.title LIKE ? COLLATE NOCASE OR EXISTS (
                SELECT 1 FROM messages m
                WHERE m.conversation_id = c.conversation_id AND m.content LIKE ? COLLATE NOCASE
            )
        )
        ORDER BY c.updated_at DESC
    """
    term = f"%{search.strip()}%"
    try:
        with _database(database_path) as connection:
            rows = connection.execute(query, (search.strip(), term, term)).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as error:
        raise ChatHistoryError("Chat history could not be loaded.") from error


def get_messages(conversation_id: str, database_path: Path = DATABASE_PATH) -> list[dict[str, object]]:
    try:
        with _database(database_path) as connection:
            rows = connection.execute(
                """
                SELECT message_id, conversation_id, role, content, timestamp, source_references
                FROM messages WHERE conversation_id = ? ORDER BY timestamp, message_id
                """,
                (conversation_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["sources"] = _decode_sources(str(item.pop("source_references")))
            result.append(item)
        return result
    except sqlite3.Error as error:
        raise ChatHistoryError("This conversation could not be opened.") from error


def rename_conversation(conversation_id: str, title: str, database_path: Path = DATABASE_PATH) -> None:
    cleaned = " ".join(title.split())[:MAX_TITLE_LENGTH]
    if not cleaned:
        raise ChatHistoryError("Enter a conversation title.")
    try:
        with _database(database_path) as connection:
            cursor = connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                (cleaned, _now(), conversation_id),
            )
            if cursor.rowcount == 0:
                raise ChatHistoryError("That conversation no longer exists.")
    except sqlite3.Error as error:
        raise ChatHistoryError("Conversation rename failed.") from error


def delete_conversation(conversation_id: str, database_path: Path = DATABASE_PATH) -> None:
    try:
        with _database(database_path) as connection:
            connection.execute("DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,))
    except sqlite3.Error as error:
        raise ChatHistoryError("Conversation deletion failed.") from error


def clear_conversations(database_path: Path = DATABASE_PATH) -> None:
    try:
        with _database(database_path) as connection:
            connection.execute("DELETE FROM conversations")
    except sqlite3.Error as error:
        raise ChatHistoryError("Chat history could not be cleared.") from error


def conversation_pdf(title: str, created_at: str, messages: list[dict[str, object]]) -> bytes:
    """Create a compact downloadable PDF without a third-party runtime dependency."""
    page_width, page_height, margin = 595, 842, 52
    pages: list[list[tuple[str, int, int]]] = [[]]
    y = page_height - margin

    def add_line(text: str, size: int = 10, leading: int = 14) -> None:
        nonlocal y
        safe = text.encode("latin-1", "replace").decode("latin-1")
        for line in textwrap.wrap(safe, width=100, break_long_words=True, break_on_hyphens=False) or [""]:
            if y < margin:
                pages.append([])
                y = page_height - margin
            pages[-1].append((line, size, y))
            y -= leading

    add_line("University Academic AI Assistant", 16, 22)
    add_line(f"Conversation: {title}", 12, 18)
    add_line(f"Created: {created_at}", 9, 16)
    y -= 8
    for message in messages:
        role = "Student" if message.get("role") == "user" else "AI Assistant"
        add_line(role, 11, 16)
        add_line(str(message.get("content", "")), 10, 14)
        sources = message.get("sources", [])
        if isinstance(sources, list) and sources:
            references = ", ".join(
                f"{source.get('source', 'Unknown')} — Page {source.get('page', '?')}"
                for source in sources if isinstance(source, dict)
            )
            if references:
                add_line(f"Sources: {references}", 9, 14)
        y -= 6

    def escape_pdf(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    objects.extend((b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"))
    page_object_numbers: list[int] = []
    for page in pages:
        commands = ["BT"]
        for line, size, line_y in page:
            font = "F2" if size >= 11 else "F1"
            commands.append(f"/{font} {size} Tf 1 0 0 1 {margin} {line_y} Tm ({escape_pdf(line)}) Tj")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1", "replace")
        page_number = len(objects) + 1
        content_number = page_number + 1
        page_object_numbers.append(page_number)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_number} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(f'{number} 0 R' for number in page_object_numbers)}] /Count {len(page_object_numbers)} >>".encode()

    payload = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, content in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode())
        payload.extend(content)
        payload.extend(b"\nendobj\n")
    start_xref = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    payload.extend(b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:]))
    payload.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start_xref}\n%%EOF\n".encode())
    return bytes(payload)
