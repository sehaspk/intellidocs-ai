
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
DATABASE_PATH = DATA_DIR / "workspaces.db"

DEFAULT_WORKSPACE_ID = "default"
DEFAULT_WORKSPACE_NAME = "Default Workspace"

DATABASE_TIMEOUT = 10


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextmanager
def get_connection():
    """
    Create a database connection with safe transaction handling.

    Connections are automatically closed after use.
    Failed transactions are rolled back.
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


def validate_workspace_id(workspace_id):
    if not isinstance(workspace_id, str):
        raise ValueError("Invalid workspace ID.")

    workspace_id = workspace_id.strip()

    if not workspace_id:
        raise ValueError("Workspace ID cannot be empty.")

    return workspace_id


def validate_workspace_name(name):
    if not isinstance(name, str):
        raise ValueError("Workspace name must be text.")

    name = name.strip()

    if not name:
        raise ValueError("Workspace name cannot be empty.")

    if len(name) > 50:
        raise ValueError("Workspace name cannot exceed 50 characters.")

    return name


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_workspaces():
    """
    Create the workspace table and ensure the default workspace exists.
    Safe to call multiple times.
    """

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS workspaces (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                name_key TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        existing = connection.execute("""
            SELECT id
            FROM workspaces
            WHERE id = ?
        """, (DEFAULT_WORKSPACE_ID,)).fetchone()

        if existing is None:

            timestamp = get_timestamp()

            connection.execute("""
                INSERT INTO workspaces (
                    id,
                    name,
                    name_key,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                DEFAULT_WORKSPACE_ID,
                DEFAULT_WORKSPACE_NAME,
                DEFAULT_WORKSPACE_NAME.casefold(),
                timestamp,
                timestamp
            ))


# ============================================================
# CREATE WORKSPACE
# ============================================================

def create_workspace(name):
    """
    Create a workspace with a unique ID and name.
    """

    name = validate_workspace_name(name)

    workspace_id = uuid.uuid4().hex
    timestamp = get_timestamp()

    try:

        with get_connection() as connection:

            connection.execute("""
                INSERT INTO workspaces (
                    id,
                    name,
                    name_key,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                workspace_id,
                name,
                name.casefold(),
                timestamp,
                timestamp
            ))

    except sqlite3.IntegrityError as error:

        raise ValueError(
            "A workspace with this name already exists."
        ) from error

    except sqlite3.Error as error:

        raise RuntimeError(
            f"Unable to create workspace: {error}"
        ) from error

    return workspace_id


# ============================================================
# LIST WORKSPACES
# ============================================================

def list_workspaces():
    """
    Return all workspaces.

    Default Workspace is always listed first.
    """

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                id,
                name,
                created_at,
                updated_at
            FROM workspaces
            ORDER BY
                CASE WHEN id = 'default' THEN 0 ELSE 1 END,
                name COLLATE NOCASE
        """).fetchall()

    return [dict(row) for row in rows]


# ============================================================
# GET WORKSPACE
# ============================================================

def get_workspace(workspace_id):
    """
    Retrieve one workspace by ID.
    """

    workspace_id = validate_workspace_id(workspace_id)

    with get_connection() as connection:

        row = connection.execute("""
            SELECT
                id,
                name,
                created_at,
                updated_at
            FROM workspaces
            WHERE id = ?
        """, (workspace_id,)).fetchone()

    return dict(row) if row else None


# ============================================================
# RENAME WORKSPACE
# ============================================================

def rename_workspace(workspace_id, new_name):
    """
    Rename an existing workspace.

    The default workspace cannot be renamed.
    Workspace names must remain unique.
    """

    workspace_id = validate_workspace_id(workspace_id)
    new_name = validate_workspace_name(new_name)

    if workspace_id == DEFAULT_WORKSPACE_ID:
        raise ValueError(
            "The default workspace cannot be renamed."
        )

    try:

        with get_connection() as connection:

            cursor = connection.execute("""
                UPDATE workspaces
                SET
                    name = ?,
                    name_key = ?,
                    updated_at = ?
                WHERE id = ?
            """, (
                new_name,
                new_name.casefold(),
                get_timestamp(),
                workspace_id
            ))

            if cursor.rowcount == 0:
                raise ValueError("Workspace does not exist.")

    except sqlite3.IntegrityError as error:

        raise ValueError(
            "A workspace with this name already exists."
        ) from error

    except sqlite3.Error as error:

        raise RuntimeError(
            f"Unable to rename workspace: {error}"
        ) from error


# ============================================================
# DELETE WORKSPACE
# ============================================================

def delete_workspace(workspace_id):
    """
    Delete a workspace record.

    The default workspace cannot be deleted.

    IMPORTANT:
    The application must check that the workspace contains
    no documents or conversations before calling this function.
    Documents and conversations are stored separately from
    this workspace database.
    """

    workspace_id = validate_workspace_id(workspace_id)

    if workspace_id == DEFAULT_WORKSPACE_ID:
        raise ValueError(
            "The default workspace cannot be deleted."
        )

    try:

        with get_connection() as connection:

            cursor = connection.execute("""
                DELETE FROM workspaces
                WHERE id = ?
            """, (workspace_id,))

            if cursor.rowcount == 0:
                raise ValueError("Workspace does not exist.")

    except sqlite3.Error as error:

        raise RuntimeError(
            f"Unable to delete workspace: {error}"
        ) from error
