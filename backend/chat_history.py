
import json
import sqlite3
import uuid

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DATABASE_PATH = DATA_DIR / "chat_history.db"

DEFAULT_WORKSPACE_ID = "default"

DATABASE_TIMEOUT = 10


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextmanager
def get_connection():
    """
    Open a database connection with safe transaction handling.

    Automatically commits successful operations,
    rolls back failed operations and closes connections.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=DATABASE_TIMEOUT
    )

    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")

        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ============================================================
# UTILITIES
# ============================================================

def get_timestamp():
    return datetime.now(timezone.utc).isoformat()


def validate_conversation_id(conversation_id):
    if not isinstance(conversation_id, str):
        raise ValueError("Invalid conversation ID.")

    conversation_id = conversation_id.strip()

    if not conversation_id:
        raise ValueError("Conversation ID cannot be empty.")

    return conversation_id


def validate_workspace_id(workspace_id):
    if not isinstance(workspace_id, str):
        raise ValueError("Invalid workspace ID.")

    workspace_id = workspace_id.strip()

    if not workspace_id:
        raise ValueError("Workspace ID cannot be empty.")

    return workspace_id


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_database():
    """
    Initialize conversation and message tables.

    Safely migrates older databases by adding workspace_id
    when it does not already exist.
    """

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                document_id TEXT,
                scope_label TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(conversations)"
            ).fetchall()
        }

        if "workspace_id" not in columns:

            connection.execute("""
                ALTER TABLE conversations
                ADD COLUMN workspace_id TEXT NOT NULL DEFAULT 'default'
            """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_updated
            ON conversations(updated_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversations_workspace
            ON conversations(workspace_id, updated_at)
        """)


# ============================================================
# CREATE CONVERSATION
# ============================================================

def create_conversation(
    document_id=None,
    scope_label="🌐 Search All Documents",
    workspace_id=DEFAULT_WORKSPACE_ID
):
    """
    Create a new conversation inside a workspace.
    """

    workspace_id = validate_workspace_id(workspace_id)

    if document_id is not None and not isinstance(document_id, str):
        raise ValueError("Invalid document ID.")

    if not isinstance(scope_label, str) or not scope_label.strip():
        raise ValueError("A valid conversation scope is required.")

    conversation_id = str(uuid.uuid4())
    timestamp = get_timestamp()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO conversations (
                id,
                title,
                document_id,
                scope_label,
                created_at,
                updated_at,
                workspace_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            conversation_id,
            "New conversation",
            document_id,
            scope_label,
            timestamp,
            timestamp,
            workspace_id
        ))

    return conversation_id


# ============================================================
# LIST CONVERSATIONS
# ============================================================

def list_conversations(workspace_id=None):
    """
    Return conversations.

    If workspace_id is provided, only conversations
    belonging to that workspace are returned.
    """

    with get_connection() as connection:

        if workspace_id is None:

            rows = connection.execute("""
                SELECT *
                FROM conversations
                ORDER BY updated_at DESC
            """).fetchall()

        else:

            workspace_id = validate_workspace_id(workspace_id)

            rows = connection.execute("""
                SELECT *
                FROM conversations
                WHERE workspace_id = ?
                ORDER BY updated_at DESC
            """, (workspace_id,)).fetchall()

    return [dict(row) for row in rows]


# ============================================================
# GET CONVERSATION
# ============================================================

def get_conversation(conversation_id):
    """
    Retrieve one conversation by ID.
    """

    conversation_id = validate_conversation_id(conversation_id)

    with get_connection() as connection:

        row = connection.execute("""
            SELECT *
            FROM conversations
            WHERE id = ?
        """, (conversation_id,)).fetchone()

    return dict(row) if row else None


# ============================================================
# UPDATE CONVERSATION SCOPE
# ============================================================

def update_conversation_scope(
    conversation_id,
    document_id,
    scope_label
):
    """
    Update the document scope associated with a conversation.
    """

    conversation_id = validate_conversation_id(conversation_id)

    if document_id is not None and not isinstance(document_id, str):
        raise ValueError("Invalid document ID.")

    if not isinstance(scope_label, str) or not scope_label.strip():
        raise ValueError("A valid conversation scope is required.")

    with get_connection() as connection:

        cursor = connection.execute("""
            UPDATE conversations
            SET
                document_id = ?,
                scope_label = ?,
                updated_at = ?
            WHERE id = ?
        """, (
            document_id,
            scope_label,
            get_timestamp(),
            conversation_id
        ))

        if cursor.rowcount == 0:
            raise ValueError("Conversation does not exist.")


# ============================================================
# DELETE CONVERSATION
# ============================================================

def delete_conversation(conversation_id):
    """
    Delete a conversation and its messages.

    Message deletion is handled by ON DELETE CASCADE.
    """

    conversation_id = validate_conversation_id(conversation_id)

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (conversation_id,))

        if cursor.rowcount == 0:
            raise ValueError("Conversation does not exist.")


# ============================================================
# CLEAR CONVERSATION MESSAGES
# ============================================================

def clear_conversation_messages(conversation_id):
    """
    Clear messages while keeping the conversation.
    """

    conversation_id = validate_conversation_id(conversation_id)

    timestamp = get_timestamp()

    with get_connection() as connection:

        conversation = connection.execute("""
            SELECT id
            FROM conversations
            WHERE id = ?
        """, (conversation_id,)).fetchone()

        if conversation is None:
            raise ValueError("Conversation does not exist.")

        connection.execute("""
            DELETE FROM messages
            WHERE conversation_id = ?
        """, (conversation_id,))

        connection.execute("""
            UPDATE conversations
            SET
                title = 'New conversation',
                updated_at = ?
            WHERE id = ?
        """, (timestamp, conversation_id))


# ============================================================
# ADD MESSAGE
# ============================================================

def add_message(conversation_id, role, content, sources=None):
    """
    Add a user or assistant message to a conversation.

    Automatically updates the conversation timestamp.
    The first user message becomes the conversation title.
    """

    conversation_id = validate_conversation_id(conversation_id)

    if role not in ("user", "assistant"):
        raise ValueError("Invalid message role.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")

    if sources is None:
        sources = []

    try:
        sources_json = json.dumps(
            sources,
            ensure_ascii=False
        )

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Message sources must contain valid JSON data."
        ) from error

    timestamp = get_timestamp()

    with get_connection() as connection:

        conversation = connection.execute("""
            SELECT id, title
            FROM conversations
            WHERE id = ?
        """, (conversation_id,)).fetchone()

        if conversation is None:
            raise ValueError("Conversation does not exist.")

        connection.execute("""
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                sources_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            conversation_id,
            role,
            content,
            sources_json,
            timestamp
        ))

        if role == "user" and conversation["title"] == "New conversation":

            title = content.strip().replace("\n", " ")

            if len(title) > 60:
                title = title[:57] + "..."

            connection.execute("""
                UPDATE conversations
                SET
                    title = ?,
                    updated_at = ?
                WHERE id = ?
            """, (
                title,
                timestamp,
                conversation_id
            ))

        else:

            connection.execute("""
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?
            """, (
                timestamp,
                conversation_id
            ))


# ============================================================
# GET MESSAGES
# ============================================================

def get_messages(conversation_id):
    """
    Retrieve all messages in chronological order.

    Invalid source JSON is handled safely.
    """

    conversation_id = validate_conversation_id(conversation_id)

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                role,
                content,
                sources_json,
                created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()

    messages = []

    for row in rows:

        try:
            sources = json.loads(row["sources_json"])

            if not isinstance(sources, list):
                sources = []

        except (json.JSONDecodeError, TypeError):
            sources = []

        messages.append({
            "role": row["role"],
            "content": row["content"],
            "sources": sources,
            "created_at": row["created_at"]
        })

    return messages
